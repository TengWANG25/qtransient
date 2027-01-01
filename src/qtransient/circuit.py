"""Circuit description (netlist) for EMT simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Union

from . import (battery, composite_load, data_center, generator, grid_following, grid_forming, line, models, motor,
               rectifier, regulators, single_phase_motor, transformer)
from .sources import Waveform, WaveformLike, as_waveform

#: Node names that refer to the ground (reference) node.
GROUND_NAMES = frozenset({"0", "gnd", "GND", "ground"})


def is_ground(node: str) -> bool:
    return node in GROUND_NAMES


@dataclass(frozen=True)
class Element:
    """One circuit element.

    ``kind`` is one of ``"R"`` (also switches), ``"L"``, ``"C"``, ``"D"``
    (diode), ``"W"`` (conductor of a line), ``"V"`` (voltage source) and ``"I"``
    (current source). For passive elements the positive current direction is
    from ``n1`` to ``n2``. A diode conducts from ``n1`` (anode) to ``n2``
    (cathode). Its ``value`` is the on-state resistance.
    """

    name: str
    kind: str
    n1: str
    n2: str
    value: Optional[float] = None
    waveform: Optional[Waveform] = None
    r_series: Optional[float] = None
    off_ohm: Optional[float] = None
    forward_v: Optional[float] = None


@dataclass(frozen=True)
class Assembly:
    """What a circuit remembers of a model that it builds from several elements."""

    label: str  # its line in Circuit.summary
    parts: frozenset  # names of its elements
    inside: frozenset  # those of them whose own current is not reported
    currents: dict  # name of a reported current -> [(element, sign), ...]


def _check_positive(name: str, label: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name}: {label} must be a positive finite number, got {value!r}")
    return value


class Circuit:
    """A lumped-element circuit built element by element.

    Example
    -------
    >>> import qtransient as qt
    >>> ckt = qt.Circuit("RC")
    >>> ckt.add_voltage_source("Vs", "n1", "0", qt.step(1.0))
    >>> ckt.add_resistor("R1", "n1", "n2", 10.0)
    >>> ckt.add_capacitor("C1", "n2", "0", 1e-3)

    Node ``"0"`` (also ``"gnd"``, ``"GND"`` or ``"ground"``) is the reference.
    """

    def __init__(self, name: str = "circuit") -> None:
        self.name = name
        self.elements: list[Element] = []
        self._names: set[str] = set()
        self._mutual: dict[tuple[str, str], float] = {}
        self._open: set[str] = set()  # switches that are open at the start
        self._models: dict[str, Assembly] = {}  # transformers, rectifiers, inverters, ...
        self._controlled: dict = {}  # data of what acts at every sample: inverters, batteries, models
        self._lines: dict[str, line.Line] = {}
        self._expected: dict[str, complex] = {}  # peak phasors at nodes, where the search for a steady state begins

    # ------------------------------------------------------------------ helpers
    def _add(self, element: Element) -> "Circuit":
        if not isinstance(element.name, str) or not element.name:
            raise ValueError("element name must be a non-empty string")
        if element.name in self._names:
            raise ValueError(f"duplicate element name {element.name!r}")
        for node in (element.n1, element.n2):
            if not isinstance(node, str) or not node:
                raise ValueError(f"{element.name}: node names must be non-empty strings")
        if element.n1 == element.n2 or (is_ground(element.n1) and is_ground(element.n2)):
            raise ValueError(f"{element.name}: both terminals are on the same node")
        self._names.add(element.name)
        self.elements.append(element)
        return self

    # ----------------------------------------------------------------- elements
    def add_resistor(self, name: str, n1: str, n2: str, resistance: float) -> "Circuit":
        """Resistor in ohms between ``n1`` and ``n2``."""
        r = _check_positive(name, "resistance", resistance)
        return self._add(Element(name, "R", n1, n2, value=r))

    def add_switch(self, name: str, n1: str, n2: str, on_ohm: float = 1e-3,
                   closed: bool = True) -> "Circuit":
        """Switch between ``n1`` and ``n2``: ``on_ohm`` if closed, no connection if open.

        ``closed`` is the state at the start. An event or a control changes it,
        see :func:`qtransient.simulate`. A closed switch conducts both ways.
        """
        r = _check_positive(name, "on_ohm", on_ohm)
        if not isinstance(closed, bool):
            raise TypeError(f"{name}: closed must be True or False")
        self._add(Element(name, "R", n1, n2, value=r))
        if not closed:
            self._open.add(name)
        return self

    def add_diode(self, name: str, anode: str, cathode: str, on_ohm: float = 1e-3,
                  off_ohm: float = 1e6, forward_v: float = 0.0) -> "Circuit":
        """Diode that conducts from ``anode`` to ``cathode``.

        Above the forward voltage ``forward_v`` it is ``on_ohm`` in series with
        that voltage. Below it blocks. The leakage resistance ``off_ohm`` is
        always in parallel. :func:`qtransient.simulate` finds the instants at
        which it turns on and off.
        """
        on = _check_positive(name, "on_ohm", on_ohm)
        off = _check_positive(name, "off_ohm", off_ohm)
        drop = float(forward_v)
        if not on < off:
            raise ValueError(f"{name}: off_ohm must be larger than on_ohm")
        if not math.isfinite(drop) or drop < 0:
            raise ValueError(f"{name}: forward_v must be a finite number, zero or larger")
        return self._add(Element(name, "D", anode, cathode, value=on, off_ohm=off, forward_v=drop))

    def add_inductor(self, name: str, n1: str, n2: str, inductance: float) -> "Circuit":
        """Inductor in henries between ``n1`` and ``n2``."""
        val = _check_positive(name, "inductance", inductance)
        return self._add(Element(name, "L", n1, n2, value=val))

    def add_mutual_inductance(self, first: str, second: str, mutual_h: float) -> "Circuit":
        """Couple two existing inductors with signed mutual inductance in henries.

        The first terminal of each winding is the dot reference. Positive
        mutual inductance gives aiding flux for currents entering both dots.
        The complete inductance matrix is checked at simulation or gain setup
        so that the order of pair declarations does not matter.
        """
        coils = [next((el for el in reversed(self.elements) if el.name == name), None) for name in (first, second)]
        if any(el is None or el.kind != "L" for el in coils):
            raise ValueError("both names must refer to existing inductors")
        if first == second:
            raise ValueError("mutual inductance requires two distinct inductors")
        pair = tuple(sorted((first, second)))
        if pair in self._mutual:
            raise ValueError(f"duplicate mutual inductance for {pair}")
        m = float(mutual_h)
        limit = math.sqrt(coils[0].value) * math.sqrt(coils[1].value)
        if not math.isfinite(m) or abs(m) >= limit:
            raise ValueError("mutual inductance must be finite with |M| < sqrt(L1 L2)")
        self._mutual[pair] = m
        return self

    def add_transformer(self, name: str, hv: Sequence[str], lv: Sequence[str], group: str, *,
                        rated_va: float, hv_v: float, lv_v: float, frequency_hz: float,
                        reactance_pu: float, resistance_pu: float = 0.0, magnetizing_pu: float = 0.005,
                        core_loss_pu: float = 0.0, hv_neutral: Optional[str] = None,
                        lv_neutral: Optional[str] = None) -> "Circuit":
        """Three-phase transformer with two windings per phase, from its nameplate data.

        Parameters
        ----------
        hv, lv : three node names each
            Terminals of phases a, b and c on the high- and the low-voltage side.
        group : str
            Vector group, such as ``"Dyn11"`` or ``"YNd1"``. Capitals describe the
            high-voltage side, small letters the low-voltage side: D for delta, Y
            for wye, N for a neutral that is brought out. The clock number tells
            how far the low voltage lags, in steps of 30 degrees.
        rated_va : float
            Rated power of all three phases together, in volt-amperes.
        hv_v, lv_v : float
            Rated voltages between two phases, RMS, in volts.
        frequency_hz : float
            Rated frequency. The reactances belong to it.
        reactance_pu : float
            Leakage reactance of both windings together, in per unit.
        resistance_pu : float
            Winding resistance of both windings together. It equals the copper
            loss at rated current in per unit of ``rated_va``.
        magnetizing_pu : float
            Magnetizing current at rated voltage, in per unit of the rated current.
        core_loss_pu : float
            Core loss at rated voltage, in per unit of ``rated_va``.
        hv_neutral, lv_neutral : str, optional
            Node of a neutral that is brought out. It is grounded by default.

        Results give the currents into the terminals as ``name.hv.a`` to
        ``name.lv.c``, into a neutral that is brought out as ``name.hv.n``, and
        through the winding of a delta side from phase a to b as ``name.hv.ab``.
        The core does not saturate.
        """
        transformer.add(self, name, hv, lv, group, rated_va=rated_va, hv_v=hv_v, lv_v=lv_v,
                        frequency_hz=frequency_hz, reactance_pu=reactance_pu, resistance_pu=resistance_pu,
                        magnetizing_pu=magnetizing_pu, core_loss_pu=core_loss_pu,
                        hv_neutral=hv_neutral, lv_neutral=lv_neutral)
        return self

    def add_rectifier(self, name: str, ac: Sequence[str], plus: str, minus: str, *,
                      on_ohm: float = 1e-3, off_ohm: float = 1e6, forward_v: float = 0.0,
                      snubber_ohm: Optional[float] = None,
                      snubber_f: Optional[float] = None) -> "Circuit":
        """Diode bridge that feeds a DC side from three phases or from two wires.

        Parameters
        ----------
        ac : three node names, or two
            Phases a, b and c, or the two wires of a single phase.
        plus, minus : str
            Nodes of the DC side. Either of them may be ground, but not both.
        on_ohm, off_ohm, forward_v : float
            Data of each diode, see :meth:`add_diode`.
        snubber_ohm, snubber_f : float, optional
            Resistor and capacitor in series across each diode. Give both or none.

        Results give the currents into the AC terminals as ``name.a``, ``name.b``
        and ``name.c``, the current that leaves at ``plus`` as ``name.dc`` and
        those of the diodes as ``name.a+`` (from phase a to ``plus``) to
        ``name.c-`` (from ``minus`` to phase c).
        """
        rectifier.add(self, name, ac, plus, minus, on_ohm=on_ohm, off_ohm=off_ohm, forward_v=forward_v,
                      snubber_ohm=snubber_ohm, snubber_f=snubber_f)
        return self

    def add_grid_following_inverter(self, name: str, nodes: Sequence[str], *, rated_va: float, rated_v: float,
                                    frequency_hz: float, p_w: WaveformLike = 0.0, q_var: WaveformLike = 0.0,
                                    dc: Optional[Sequence[str]] = None,
                                    filter_x_pu: float = 0.15, filter_r_pu: float = 0.005,
                                    capacitor_pu: float = 0.05, damping_pu: float = 0.5,
                                    current_loop_s: float = 1e-3, pll_hz: float = 30.0,
                                    voltage_filter_s: float = 5e-3, current_limit_pu: float = 1.1,
                                    priority: str = "q") -> "Circuit":
        """Three-phase grid-following inverter with an averaged bridge, an LC filter and its controls.

        A phase-locked loop follows the voltage at the terminals, and a current
        controller delivers the active and reactive power of the set-points. The
        bridge has no switching ripple. Its DC side is stiff unless you connect it
        with ``dc``, for example to a battery and a capacitor.

        Parameters
        ----------
        nodes : three node names
            Phases a, b and c.
        rated_va, rated_v, frequency_hz : float
            Rated power of all phases, voltage between phases (RMS) and frequency.
        p_w, q_var : float or callable
            Active and reactive power into the network. A function of time ``f(t)``
            is evaluated during the run. A control can change them with
            ``now.set("name.p", watts)`` and ``now.set("name.q", vars)``.
        dc : two node names, optional
            Plus and minus of the DC side. The bridge takes its power from there,
            and the voltage between them limits what it can give. It starts when
            this voltage reaches the peak of the voltage between two phases. Put a
            capacitor between the two nodes and connect one of them to ground.
        filter_x_pu, filter_r_pu : float
            Reactance and resistance between the bridge and the terminals.
        capacitor_pu, damping_pu : float
            Susceptance of the capacitors at the terminals and the resistor in
            series with each of them.
        current_loop_s : float
            Time constant with which the current follows its reference.
        pll_hz : float
            Natural frequency of the phase-locked loop. Its damping ratio is 0.71.
        voltage_filter_s : float
            Time constant of the voltage measurement behind the current references.
        current_limit_pu : float
            Largest magnitude of the current references.
        priority : {"q", "p"}
            Which reference is kept when the limit is reached.

        Per-unit values refer to ``rated_va`` and ``rated_v``. Results give the
        currents out of the terminals as ``name.a``, ``name.b`` and ``name.c``.
        ``run.signals`` has ``name.p`` and ``name.q``, the voltage between phases
        ``name.v`` (RMS), the frequency of the phase-locked loop ``name.hz``, the
        bridge current in its frame, ``name.id`` and ``name.iq`` (peak values), and the
        voltage between phases that the bridge has to give, ``name.e`` (RMS).

        With ``dc`` there is also the current that the inverter takes at plus,
        ``name.dc``. The signal ``name.m`` is the share that ``name.e`` has of the
        largest voltage that the DC side allows.
        """
        grid_following.add(self, name, nodes, rated_va=rated_va, rated_v=rated_v, frequency_hz=frequency_hz,
                           p_w=p_w, q_var=q_var, dc=dc, filter_x_pu=filter_x_pu, filter_r_pu=filter_r_pu,
                           capacitor_pu=capacitor_pu, damping_pu=damping_pu, current_loop_s=current_loop_s,
                           pll_hz=pll_hz, voltage_filter_s=voltage_filter_s, current_limit_pu=current_limit_pu,
                           priority=priority)
        return self

    def add_grid_forming_inverter(self, name: str, nodes: Sequence[str], *, rated_va: float, rated_v: float,
                                  frequency_hz: float, p_w: WaveformLike = 0.0, q_var: WaveformLike = 0.0,
                                  v_pu: WaveformLike = 1.0, dc: Optional[Sequence[str]] = None,
                                  filter_x_pu: float = 0.15, filter_r_pu: float = 0.005,
                                  capacitor_pu: float = 0.05, damping_pu: float = 0.5,
                                  p_droop_pu: float = 0.01, q_droop_pu: float = 0.05,
                                  p_filter_s: float = 0.01, q_filter_s: float = 0.01,
                                  voltage_filter_s: float = 0.01, voltage_loop_s: float = 0.17,
                                  current_limit_pu: float = 1.2, current_loop_s: float = 1e-3,
                                  start_s: Optional[float] = None, rise_s: float = 0.1,
                                  angle_deg: float = 0.0) -> "Circuit":
        """Three-phase grid-forming inverter with an averaged bridge, an LC filter and its controls.

        The bridge is a voltage source behind the inductor of the filter. Its frequency falls
        with the active power that it delivers and its voltage with the reactive power, as in
        the model REGFM_A1. So it can supply an island alone, share the load with other
        sources, or work on a grid. The current stays below a limit.

        Parameters
        ----------
        nodes : three node names
            Phases a, b and c.
        rated_va, rated_v, frequency_hz : float
            Rated power of all phases, voltage between phases (RMS) and frequency.
        p_w, q_var, v_pu : float or callable
            Set-points: the frequency is the rated one when the inverter delivers ``p_w``, and
            the voltage at the terminals is ``v_pu`` when it delivers ``q_var``. They can be
            functions of time. A control changes them with ``now.set("name.p_w", watts)``.
        dc : two node names, optional
            Plus and minus of the DC side. The bridge takes its power from there, and the
            voltage between them limits what it can give. It starts when this voltage
            reaches the peak of the voltage between two phases. Put a capacitor between
            the two nodes and connect one of them to ground.
        filter_x_pu, filter_r_pu : float
            Reactance and resistance between the bridge and the terminals.
        capacitor_pu, damping_pu : float
            Susceptance of the capacitors at the terminals and the resistor in
            series with each of them.
        p_droop_pu, q_droop_pu : float
            How far the frequency falls between no load and rated active power, and the
            voltage between no load and rated reactive power, as shares of the rated values.
        p_filter_s, q_filter_s, voltage_filter_s : float
            Time constants with which the controls measure the active power, the reactive
            power and the voltage. A larger ``p_filter_s`` acts like inertia.
        voltage_loop_s : float
            Time constant with which the control corrects the voltage at the terminals.
        current_limit_pu, current_loop_s : float
            Largest current of the bridge, and the time constant with which a current
            controller keeps it at this limit.
        start_s, rise_s, angle_deg : float
            Time at which the bridge starts, by default 50 ms. If there is a voltage at its
            terminals then, it takes over its magnitude and angle. Otherwise its own voltage
            rises to the set-point within ``rise_s``, with an angle like that of
            :func:`qtransient.sine`. In a run that begins in steady state the bridge works
            from the beginning, unless ``start_s`` is given.

        Per-unit values refer to ``rated_va`` and ``rated_v``. Results give the
        currents out of the terminals as ``name.a``, ``name.b`` and ``name.c``.
        ``run.signals`` has ``name.p`` and ``name.q``, the voltage between phases
        ``name.v`` (RMS), the frequency ``name.hz`` and the angle ``name.delta`` of the
        inverter in degrees, the current of the bridge along its voltage and across it,
        ``name.id`` and ``name.iq`` (peak values), and the voltage between phases that the
        bridge gives, ``name.e`` (RMS).

        With ``dc`` there is also the current that the inverter takes at plus,
        ``name.dc``. The signal ``name.m`` is the share that ``name.e`` has of the
        largest voltage that the DC side allows. The inverter works with every linear solver.
        """
        grid_forming.add(self, name, nodes, rated_va=rated_va, rated_v=rated_v, frequency_hz=frequency_hz, p_w=p_w,
                         q_var=q_var, v_pu=v_pu, dc=dc, filter_x_pu=filter_x_pu, filter_r_pu=filter_r_pu,
                         capacitor_pu=capacitor_pu, damping_pu=damping_pu, p_droop_pu=p_droop_pu,
                         q_droop_pu=q_droop_pu, p_filter_s=p_filter_s, q_filter_s=q_filter_s,
                         voltage_filter_s=voltage_filter_s, voltage_loop_s=voltage_loop_s,
                         current_limit_pu=current_limit_pu, current_loop_s=current_loop_s, start_s=start_s,
                         rise_s=rise_s, angle_deg=angle_deg)
        return self

    def add_battery(self, name: str, plus: str, minus: str, *, open_circuit_v, capacity_ah: float,
                    soc: float = 0.5, r_ohm: float, rc: Sequence[tuple[float, float]] = (),
                    rise_s: float = 20e-3) -> "Circuit":
        """Battery whose open-circuit voltage follows its state of charge.

        Parameters
        ----------
        plus, minus : str
            Its terminals. One of them may be ground.
        open_circuit_v : float, callable or pairs
            Open-circuit voltage of the whole battery. Give a number, a function of
            the state of charge from 0 to 1, or pairs ``(state of charge, volts)``
            with straight lines between them.
        capacity_ah : float
            Charge between empty and full, in ampere-hours.
        soc : float
            State of charge at the start.
        r_ohm : float
            Resistance that acts at once.
        rc : pairs of floats
            Resistors in ohms and capacitors in farads. Each pair is in parallel and
            all are in series with the battery. They let its voltage settle slowly.
        rise_s : float
            Time in which its voltage grows from zero when a run starts at rest. With
            ``start="steady"`` it is there from the beginning.

        Results give the current that leaves at ``plus`` as ``name``, so it is
        positive while the battery discharges. ``run.signals`` has the state of
        charge as ``name.soc``. The run stops with an error if the battery is empty
        or full.
        """
        battery.add(self, name, plus, minus, open_circuit_v=open_circuit_v, capacity_ah=capacity_ah, soc=soc,
                    r_ohm=r_ohm, rc=rc, rise_s=rise_s)
        return self

    def add_induction_motor(self, name: str, nodes: Sequence[str], *, rated_va: float, rated_v: float,
                            frequency_hz: float, poles: int, stator_r_pu: float, stator_x_pu: float,
                            magnetizing_x_pu: float, rotor_r_pu: float, rotor_x_pu: float,
                            second_cage_pu: Optional[tuple[float, float]] = None, inertia_s: float,
                            load_pu: Union[float, Callable[[float, float], float]] = 0.0,
                            running: Union[bool, float] = False, hold_s: float = 0.1) -> "Circuit":
        """Three-phase squirrel-cage induction motor with one or two cages and a linear core.

        Parameters
        ----------
        nodes : three node names
            Phases a, b and c. The neutral is not connected.
        rated_va, rated_v, frequency_hz, poles : float
            Base power, voltage between phases (RMS), frequency and number of poles.
        stator_r_pu, stator_x_pu : float
            Resistance and leakage reactance of the stator.
        magnetizing_x_pu : float
            Magnetizing reactance.
        rotor_r_pu, rotor_x_pu : float
            Resistance and leakage reactance of the rotor, referred to the stator.
        second_cage_pu : two floats, optional
            Resistance and reactance of a second cage, for a motor with two cages or
            deep bars. It is in parallel with ``rotor_r_pu``, and ``rotor_x_pu`` is
            in series with both.
        inertia_s : float
            Inertia constant H of motor and load: the kinetic energy at synchronous
            speed over ``rated_va``.
        load_pu : float or callable
            Torque of the load. A positive number resists the rotation, a negative one
            drives the motor as a generator. For a pump or a fan give a function
            ``f(t, speed)`` of the time in seconds and the speed in per unit, such as
            ``lambda t, speed: 0.9 * speed ** 2``. A control can set another number
            with ``now.set("name.load_pu", value)``.
        running : bool or float
            By default the motor stands still at the start. If ``running`` is True, it
            turns with the speed at which it carries its load at rated voltage. A number
            gives another speed in per unit.
        hold_s : float
            Time for which a running motor keeps this speed, while the voltages build up
            from zero. With ``running=True`` the rotor flux of a large motor also settles
            faster than in reality during this time, with a time constant of 10 ms. So the
            motor is close to its steady state when it becomes free. In a run that begins in
            steady state this motor is free at once, with the speed that belongs to its voltage.

        Per-unit values refer to ``rated_va`` and ``rated_v``. 1 per unit of torque is
        ``rated_va`` over the synchronous speed of the shaft in rad/s.

        Results give the currents into the motor as ``name.a``, ``name.b`` and
        ``name.c``. ``run.signals`` has the speed ``name.rpm``, the torque of the motor
        ``name.torque`` and of its load ``name.load`` in newton metres, and the active
        and reactive power that it draws, ``name.p`` and ``name.q``. A motor works with
        every linear solver.
        """
        motor.add(self, name, nodes, rated_va=rated_va, rated_v=rated_v, frequency_hz=frequency_hz, poles=poles,
                  stator_r_pu=stator_r_pu, stator_x_pu=stator_x_pu, magnetizing_x_pu=magnetizing_x_pu,
                  rotor_r_pu=rotor_r_pu, rotor_x_pu=rotor_x_pu, second_cage_pu=second_cage_pu, inertia_s=inertia_s,
                  load_pu=load_pu, running=running, hold_s=hold_s)
        return self

    def add_single_phase_motor(self, name: str, nodes: Sequence[str], *, rated_va: float, rated_v: float,
                               frequency_hz: float, poles: int = 2, main_r_pu: float = 0.0365,
                               main_x_pu: float = 0.0544, auxiliary_r_pu: float = 0.0729,
                               auxiliary_x_pu: float = 0.0761, turns: float = 1.22, magnetizing_x_pu: float = 2.28,
                               rotor_r_pu: float = 0.0486, rotor_x_pu: float = 0.05, capacitor_x_pu: float = 2.779,
                               inertia_s: float = 0.04,
                               load_pu: Union[float, Callable[[float, float, float], float]] = 0.0,
                               units: WaveformLike = 1, running: Union[bool, float] = False,
                               hold_s: float = 0.1) -> "Circuit":
        """Single-phase induction motor with a run capacitor, such as the compressor of an air conditioner.

        Parameters
        ----------
        nodes : two node names
            The two terminals. In a house these are the two hot wires of the 240 V supply.
        rated_va, rated_v, frequency_hz, poles : float
            Base power of one motor, voltage between its terminals (RMS), frequency and
            number of poles.
        main_r_pu, main_x_pu : float
            Resistance and leakage reactance of the main winding.
        auxiliary_r_pu, auxiliary_x_pu : float
            Resistance and leakage reactance of the auxiliary winding, which is in series
            with the run capacitor. They are its own values, not referred to the main winding.
        turns : float
            Turns of the auxiliary winding over those of the main winding.
        magnetizing_x_pu : float
            Magnetizing reactance, seen from the main winding.
        rotor_r_pu, rotor_x_pu : float
            Resistance and leakage reactance of the cage, referred to the main winding.
        capacitor_x_pu : float
            Reactance of the run capacitor at rated frequency.
        inertia_s : float
            Inertia constant H of motor and load: the kinetic energy at synchronous
            speed over ``rated_va``.
        load_pu : float or callable
            Torque of the load. A positive number resists the rotation. For a compressor
            give :func:`qtransient.compressor_load`, or a function ``f(t, speed, angle)``
            of the time in seconds, the speed in per unit and the angle of the shaft in
            radians. A control can set another number with ``now.set("name.load_pu", value)``.
        units : float or callable
            Number of equal motors in parallel, which all do the same. A function of time
            or a control with ``now.set("name.units", value)`` can change it, for example
            to disconnect motors one after the other. The number follows with a time
            constant of 2 ms.
        running : bool or float
            By default the motor stands still at the start. If ``running`` is True, it
            turns with the speed at which it carries its load at rated voltage. A number
            gives another speed in per unit.
        hold_s : float
            Time for which a running motor keeps this speed, while the voltages build up
            from zero. In a run that begins in steady state a motor with ``running=True`` is
            free at once, with the speed that belongs to its voltage.

        Per-unit values refer to ``rated_va`` and ``rated_v`` of one motor. 1 per unit of
        torque is ``rated_va`` over the synchronous speed of the shaft in rad/s. The
        default values describe a typical air conditioner.

        Results give the current of all units into the first node as ``name``.
        ``run.signals`` has the voltage ``name.v`` (RMS) and the active and reactive power
        ``name.p`` and ``name.q`` of all units, measured over the last cycle. For one motor
        it has the speed ``name.rpm``, the torque ``name.torque`` and that of the load
        ``name.load`` in newton metres, the currents of the windings ``name.main`` and
        ``name.auxiliary`` and the voltage of the capacitor ``name.capacitor``. A motor works
        with every linear solver.
        """
        single_phase_motor.add(
            self, name, nodes, rated_va=rated_va, rated_v=rated_v, frequency_hz=frequency_hz, poles=poles,
            main_r_pu=main_r_pu, main_x_pu=main_x_pu, auxiliary_r_pu=auxiliary_r_pu, auxiliary_x_pu=auxiliary_x_pu,
            turns=turns, magnetizing_x_pu=magnetizing_x_pu, rotor_r_pu=rotor_r_pu, rotor_x_pu=rotor_x_pu,
            capacitor_x_pu=capacitor_x_pu, inertia_s=inertia_s, load_pu=load_pu, units=units, running=running,
            hold_s=hold_s)
        return self

    def add_synchronous_generator(self, name: str, nodes: Sequence[str], *, rated_va: float, rated_v: float,
                                  frequency_hz: float, poles: int, xd_pu: float, xq_pu: float, xd1_pu: float,
                                  xq1_pu: Optional[float] = None, xd2_pu: float, xq2_pu: float, xl_pu: float,
                                  ra_pu: float = 0.0, td10_s: float, tq10_s: Optional[float] = None, td20_s: float,
                                  tq20_s: float, inertia_s: float, damping_pu: float = 0.0, s10: float = 0.0,
                                  s12: float = 0.0, saturation: Optional[str] = None,
                                  exciter: Optional[regulators.Exciter] = None,
                                  governor: Optional[regulators.Governor] = None,
                                  stabilizer: Optional[regulators.Stabilizer] = None,
                                  p_w: Optional[WaveformLike] = None, v_pu: WaveformLike = 1.0,
                                  angle_deg: float = 0.0, hold_s: Optional[float] = None,
                                  neutral: Optional[str] = None, x0_pu: Optional[float] = None) -> "Circuit":
        """Three-phase synchronous generator, and optionally its exciter, governor and stabilizer.

        Parameters
        ----------
        nodes : three node names
            Phases a, b and c.
        rated_va, rated_v, frequency_hz, poles : float
            Base power, voltage between phases (RMS), frequency and number of poles.
        xd_pu, xd1_pu, xd2_pu : float
            Synchronous, transient and subtransient reactance of the d axis: X_d, X'_d
            and X''_d.
        xq_pu, xq1_pu, xq2_pu : float
            The same for the q axis. Leave out ``xq1_pu`` for a machine with one damper
            winding in this axis, such as one with salient poles.
        xl_pu, ra_pu : float
            Leakage reactance and resistance of the stator.
        td10_s, td20_s, tq10_s, tq20_s : float
            Open-circuit time constants T'_d0, T''_d0, T'_q0 and T''_q0. ``tq10_s``
            belongs to ``xq1_pu``. With an infinite ``td10_s`` the flux of the field stays
            constant.
        inertia_s, damping_pu : float
            Inertia constant H of generator and turbine, and the torque that resists a
            deviation of the speed, per per unit of it.
        s10, s12, saturation : float, float and str, optional
            Saturation factors S(1.0) and S(1.2) of the open-circuit curve, as in PSS/E. By
            default, or if ``s10`` is 0, the core is linear. ``saturation`` is the model of PSS/E
            that says how it acts: ``"GENROU"``, ``"GENROE"``, ``"GENSAL"`` or ``"GENSAE"``. By default
            it is ``"GENROU"`` with ``xq1_pu`` and ``"GENSAL"`` without it.
        exciter : SEXS, EXST1, ESDC1A, ESDC2A or ESAC1A, optional
            Controls the field voltage. Without it the field voltage is constant.
        governor : TGOV1, GAST, HYGOV or IEEEG1, optional
            Controls the turbine. Without it the power of the turbine is constant.
        stabilizer : IEEEST, optional
            Adds a signal to the voltage error of the exciter that damps swings.
        p_w : float or callable, optional
            Active power that the generator delivers at the start. Later it is the load
            reference of the governor, or it sets the power of the turbine directly. In a run
            that begins in steady state, a generator without ``p_w`` delivers what the others
            leave, at its rated frequency.
        v_pu, angle_deg : float or callable, float
            Voltage at the terminals and its angle at the start, like that of
            :func:`qtransient.sine`. With ``p_w`` the angle adjusts itself, and a run that begins
            in steady state takes it as a first guess. Later ``v_pu`` is the set-point of the
            exciter.
        hold_s : float, optional
            Time until which the generator is a voltage source that settles at ``v_pu``
            and ``p_w`` or ``angle_deg``. Then it goes on as the machine that is in
            steady state there. By default 0.5 s, or 0 if ``p_w`` is missing or starts at zero.
            With 0 it is a machine from the start, which turns without a load. A run that
            begins in steady state does not need this time.
        neutral, x0_pu : str and float, optional
            Node of the star point, for example ``"0"`` if it is grounded, and the zero
            sequence reactance, which is ``xl_pu`` by default. Without ``neutral`` the
            star point is not connected.

        Per-unit values refer to ``rated_va`` and ``rated_v``. ``p_w`` and ``v_pu`` can be
        functions of time. A control changes them with ``now.set("name.p_w", watts)`` and
        ``now.set("name.v_pu", value)``. Without an exciter it sets ``name.efd_pu``.

        Results give the currents out of the generator as ``name.a``, ``name.b`` and
        ``name.c``. ``run.signals`` has the speed ``name.rpm``, the angle ``name.delta`` of
        the rotor in degrees, the voltage ``name.v``, the active and reactive power that it
        delivers, ``name.p`` and ``name.q``, the field voltage ``name.efd`` and field current
        ``name.ifd`` in per unit, the torque ``name.torque`` in newton metres and the power
        of the turbine ``name.pm``. A generator works with every linear solver.
        """
        generator.add(self, name, nodes, rated_va=rated_va, rated_v=rated_v, frequency_hz=frequency_hz, poles=poles,
                      xd_pu=xd_pu, xq_pu=xq_pu, xd1_pu=xd1_pu, xq1_pu=xq1_pu, xd2_pu=xd2_pu, xq2_pu=xq2_pu,
                      xl_pu=xl_pu, ra_pu=ra_pu, td10_s=td10_s, tq10_s=tq10_s, td20_s=td20_s, tq20_s=tq20_s,
                      inertia_s=inertia_s, damping_pu=damping_pu, s10=s10, s12=s12, saturation=saturation,
                      exciter=exciter, governor=governor, stabilizer=stabilizer, p_w=p_w, v_pu=v_pu,
                      angle_deg=angle_deg, hold_s=hold_s, neutral=neutral, x0_pu=x0_pu)
        return self

    def add_composite_load(self, name: str, nodes: Sequence[str], *, p_w: float, q_var: float = 0.0,
                           rated_v: float, frequency_hz: float,
                           model: composite_load.CMLD = composite_load.CMLD(), v_pu: float = 1.0,
                           group: str = "Dyn1", feeder_v: Optional[float] = None,
                           hold_s: float = 0.2) -> "Circuit":
        """Composite load model of WECC: motors, air conditioners, electronic and static load behind a feeder.

        Parameters
        ----------
        nodes : three node names
            Phases a, b and c of the bus.
        p_w, q_var : float
            Active and reactive power that the whole load takes at the bus at the start.
        rated_v, frequency_hz : float
            Voltage between phases of the bus (RMS) and frequency. The per-unit values refer to them.
        model : CMLD
            Data of the load, such as ``qt.CMLD(fmd=0.4)`` for 40 % air conditioners. By default they are those that
            NERC recommends as a first choice.
        v_pu : float
            Voltage of the bus at which the load takes these powers.
        group : str
            Vector group of the transformer at the substation, as in :meth:`add_transformer`. By default the side of
            the bus is a delta and the side of the feeder a grounded wye.
        feeder_v : float, optional
            Voltage between phases of the feeder. It changes only voltages and currents behind the transformer, but
            none of the powers. By default 12.47 kV, or half of ``rated_v`` if that is less.
        hold_s : float
            In a run that begins from zero, the time in which the voltages build up. Meanwhile all motors keep their
            speed, and nothing trips. In a run that begins in steady state the load is free at once.

        The powers at the start hold for the bus. Behind the transformer and the feeder the shares of
        ``model`` divide what is left of ``p_w``, and capacitors or reactors there make up for ``q_var``. When a part
        of the load trips, so does its part of them.

        Results give the currents from the bus as ``name.a``, ``name.b`` and ``name.c``, and the voltages behind the
        transformer and at the end of the feeder at the nodes ``name.low.a`` and ``name.end.a``. ``run.signals`` has
        the voltage at the end of the feeder ``name.v`` and the power of all loads there, ``name.p`` and ``name.q``.
        For the motors A, B and C there are ``name.A.p``, ``name.A.q``, the speed in per unit ``name.A.speed`` and the
        connected share ``name.A.on``. Air conditioners have ``name.D.p``, ``name.D.q``, ``name.D.on`` and the
        share that has stalled and is still connected, ``name.D.stalled``. The electronic load has ``name.E.p``,
        ``name.E.q`` and ``name.E.on``, and the static one ``name.S.p`` and ``name.S.q``. A composite load works with
        every linear solver.
        """
        composite_load.add(self, name, nodes, p_w=p_w, q_var=q_var, rated_v=rated_v, frequency_hz=frequency_hz,
                           model=model, v_pu=v_pu, group=group, feeder_v=feeder_v, hold_s=hold_s)
        return self

    def add_data_center(self, name: str, nodes: Sequence[str], *, p_w: float, q_var: Optional[float] = None,
                        rated_v: float, frequency_hz: float,
                        model: data_center.DataCenter = data_center.DataCenter(),
                        it_load: WaveformLike = 1.0, cooling_load: WaveformLike = 1.0, v_pu: float = 1.0,
                        group: str = "Dyn1", low_v: Optional[float] = None, hold_s: float = 0.2) -> "Circuit":
        """Data center: IT equipment behind uninterruptible power supplies, and the drives of its cooling.

        Parameters
        ----------
        nodes : three node names
            Phases a, b and c of the bus.
        p_w : float
            Active power that the data center takes at the bus at the start.
        q_var : float, optional
            Reactive power at the bus at the start. What the transformer and the power factors in ``model`` do not
            explain belongs to both loads and leaves with them. By default it is what these take.
        rated_v, frequency_hz : float
            Voltage between phases of the bus (RMS) and frequency. The per-unit values refer to them.
        model : DataCenter
            Data of the power supplies, the cooling and the transformer, such as ``qt.DataCenter(lockout=3)``.
            ``qt.DataCenter(cooling=qt.VFD())`` gives the drives of the cooling a diode bridge.
        it_load, cooling_load : float or function of time
            Powers that the IT equipment and the cooling want, over those at the start. A control sets them as
            ``name.it`` and ``name.cooling``.
        v_pu : float
            Voltage of the bus at which the data center takes these powers.
        group : str
            Vector group of the transformer, as in :meth:`add_transformer`. By default the side of the bus is a delta
            and the other side a grounded wye.
        low_v : float, optional
            Voltage between phases behind the transformer. It changes only voltages and currents there, but none of
            the powers. By default 480 V, or half of ``rated_v`` if that is less.
        hold_s : float
            In a run that begins from zero, the time in which the voltages build up. Meanwhile nothing ceases. In a
            run that begins in steady state the protection works at once.

        Results give the currents from the bus as ``name.a``, ``name.b`` and ``name.c``, and the voltages behind the
        transformer at the nodes ``name.low.a`` and so on. ``run.signals`` has the active and reactive power behind
        the transformer, ``name.p`` and ``name.q``, the voltage there between phases ``name.v`` and the frequency
        ``name.hz``. For the IT equipment there are the powers from the grid ``name.it.p`` and ``name.it.q``, the
        share on the grid ``name.it.on``, the voltage that its protection sees in per unit ``name.it.v`` and the power
        from the batteries ``name.it.backup``. The cooling has the same signals, but the power that it lacks is
        ``name.cooling.missing``. ``name.dips`` counts the voltage dips of the last ``window_s`` seconds.

        With ``DataCenter(cooling=qt.VFD())`` the drives have a diode bridge. Their currents are then ``name.cooling.a``
        and so on, ``name.cooling.v`` is their DC voltage, and the run needs the default solver. Without it a data
        center works with every linear solver.
        """
        data_center.add(self, name, nodes, p_w=p_w, q_var=q_var, rated_v=rated_v, frequency_hz=frequency_hz,
                        model=model, it_load=it_load, cooling_load=cooling_load, v_pu=v_pu, group=group, low_v=low_v,
                        hold_s=hold_s)
        return self

    def add_line(self, name: str, start: Union[str, Sequence[str]], end: Union[str, Sequence[str]], *,
                 length_km: float, r_ohm_per_km: Union[float, Sequence[float]] = 0.0,
                 l_h_per_km: Union[float, Sequence[float]],
                 c_f_per_km: Union[float, Sequence[float]]) -> "Circuit":
        """Transmission line on which waves travel, for one conductor or three phases.

        Parameters
        ----------
        start, end : str or three of them
            Node at each end, or the nodes of phases a, b and c.
        length_km : float
            Length in kilometres.
        r_ohm_per_km, l_h_per_km, c_f_per_km : float or two of them
            Resistance in ohms, inductance in henries and capacitance in farads per
            kilometre. A three-phase line needs two numbers each, the first for the
            positive and the second for the zero sequence. It is fully transposed.

        A wave needs ``length_km * sqrt(l_h_per_km * c_f_per_km)`` seconds from one
        end to the other. The time step of a simulation must not be longer.
        Results give the currents into the line as ``name.start`` and ``name.end``,
        or ``name.start.a`` to ``name.end.c``. The resistance is concentrated at the
        ends and in the middle, and the data do not depend on the frequency.
        """
        line.add(self, name, start, end, length_km=length_km, r_ohm_per_km=r_ohm_per_km,
                 l_h_per_km=l_h_per_km, c_f_per_km=c_f_per_km)
        return self

    def add_model(self, name: str, nodes: Union[str, Sequence[str]], model, *,
                  reference: Union[str, Sequence[str]] = "0") -> "Circuit":
        """User-defined model, see :class:`qtransient.Model`.

        Parameters
        ----------
        nodes : str or sequence of str
            Node of its terminal, or one node for each terminal.
        model : Model or callable
            An object of a class of yours, or a function ``f(t, v)`` that returns the
            current for the voltage ``v`` at the time ``t``.
        reference : str or sequence of str
            Node against which the voltages are measured and through which the currents
            leave, for all terminals or one for each. Ground by default.

        :func:`qtransient.simulate` solves the equations of the model together with those
        of the network at every step, also with another linear solver than sparse LU.
        Every node needs a path to ground or to a voltage source that does not lead
        through a model.

        Results give the current from the node into the model as ``name``, or for several
        terminals as ``name.a``, ``name.b`` and ``name.c`` with the names of
        ``Model.terminals``. Without names three terminals are a, b and c, and other numbers
        of them count from 1. ``run.signals`` has the states and outputs of the model
        as ``name.state``. A control changes an attribute with ``now.set("name.attribute", value)``.
        """
        models.add(self, name, nodes, model, reference)
        return self

    def add_capacitor(self, name: str, n1: str, n2: str, capacitance: float) -> "Circuit":
        """Capacitor in farads between ``n1`` and ``n2``."""
        val = _check_positive(name, "capacitance", capacitance)
        return self._add(Element(name, "C", n1, n2, value=val))

    def add_voltage_source(
        self,
        name: str,
        pos: str,
        neg: str,
        waveform: WaveformLike,
        r_series: Optional[float] = None,
    ) -> "Circuit":
        """Voltage source with ``v(pos) - v(neg) = waveform(t)``.

        Without ``r_series`` the source is ideal and ``neg`` must be ground.
        With ``r_series`` (ohms) the source is modelled by its Norton
        equivalent and may sit between any two nodes.
        """
        wf = as_waveform(waveform)
        if r_series is None:
            if not is_ground(neg):
                raise ValueError(
                    f"{name}: an ideal voltage source must have its negative terminal on ground; "
                    "pass r_series to place it between two non-ground nodes"
                )
            if is_ground(pos):
                raise ValueError(f"{name}: positive terminal cannot be ground")
            return self._add(Element(name, "V", pos, neg, waveform=wf))
        r = _check_positive(name, "r_series", r_series)
        return self._add(Element(name, "V", pos, neg, waveform=wf, r_series=r))

    def add_current_source(self, name: str, pos: str, neg: str, waveform: WaveformLike) -> "Circuit":
        """Current source. ``waveform(t)`` flows from ``pos`` through the source to ``neg``.

        This is the SPICE convention, so a positive value injects current
        into node ``neg``.
        """
        wf = as_waveform(waveform)
        return self._add(Element(name, "I", pos, neg, waveform=wf))

    # -------------------------------------------------------------------- views
    @property
    def nodes(self) -> list[str]:
        """Non-ground node names in order of first appearance."""
        seen: dict[str, None] = {}
        for el in self.elements:
            for node in (el.n1, el.n2):
                if not is_ground(node):
                    seen.setdefault(node, None)
        for data in self._own():
            for node in data.nodes + data.back:
                if not is_ground(node):
                    seen.setdefault(node, None)
        return list(seen)

    def _own(self) -> list:
        """The machines and user-defined models."""
        return [data for data in self._controlled.values() if isinstance(data, models.Placed)]

    def element(self, name: str) -> Element:
        for el in self.elements:
            if el.name == name:
                return el
        raise KeyError(f"no element named {name!r}")

    def _parts(self, names) -> dict:
        """The elements whose currents add up to each current of the results, with their signs.

        ``names`` are those of the single elements. What is inside a transformer or a rectifier is left out, and
        the currents at its terminals are added.
        """
        inside = set().union(*(model.inside for model in self._models.values()))
        out = {name: [(name, 1)] for name in names if name not in inside}
        for model in self._models.values():
            out.update(model.currents)
        return out

    def _reported(self, currents: dict) -> dict:
        """The currents of the results from those of the single elements."""
        return {name: currents[name] if name in currents else sum(sign * currents[part] for part, sign in parts)
                for name, parts in self._parts(currents).items()}

    def summary(self) -> str:
        parts = set().union(*(model.parts for model in self._models.values()))
        shown = [el for el in self.elements if el.name not in parts and el.kind != "W"]
        own = [data for data in self._own() if data.name not in self._models]
        count = len(shown) + len(self._models) + len(self._lines) + len(own)
        lines = [f"Circuit {self.name!r}: {count} elements, {len(self.nodes)} nodes"]
        units = {"R": "ohm", "L": "H", "C": "F"}
        for el in shown:
            if el.kind in units:
                state = "  (open at the start)" if el.name in self._open else ""
                lines.append(f"  {el.kind} {el.name:<8} {el.n1} -> {el.n2}  {el.value:g} {units[el.kind]}{state}")
            elif el.kind == "D":
                lines.append(f"  D {el.name:<8} {el.n1} -> {el.n2}  on {el.value:g} ohm and {el.forward_v:g} V, "
                             f"off {el.off_ohm:g} ohm")
            elif el.kind == "V":
                extra = f"  r_series={el.r_series:g} ohm" if el.r_series is not None else "  (ideal)"
                lines.append(f"  V {el.name:<8} {el.n1} -> {el.n2}{extra}")
            else:
                lines.append(f"  I {el.name:<8} {el.n1} -> {el.n2}")
        for model in self._models.values():
            lines.append(f"  {model.label}")
        for model in self._lines.values():
            lines.append(f"  W {model.label}")
        lines += [f"  {data.summary()}" for data in own]
        for (first, second), m in self._mutual.items():
            if first not in parts or second not in parts:
                lines.append(f"  M {first} <-> {second}  {m:g} H")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"Circuit(name={self.name!r}, elements={len(self.elements)}, nodes={len(self.nodes)})"
