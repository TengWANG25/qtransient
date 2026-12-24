"""Check the battery and the DC side of the inverter against differential equations.

work in progress
"""
from __future__ import annotations

import cmath
from math import exp, pi, sqrt

import numpy as np

import qtransient as qt
from validate_grid_following import ACTIVE, GRID, LOWEST, ON, W, Case, reported, straight

CELLS = 200  # in series


def cell(soc):
    """Open-circuit voltage of a lithium-ion cell."""
    return 3.685 - 1.031 * exp(-35 * soc) + 0.2156 * soc - 0.1178 * soc ** 2 + 0.3201 * soc ** 3


NEVER = straight((0, 0))


class Storage(Case):
    """The inverter of the other script with a battery, a cable and a capacitor on its DC side.

    ``fault`` is the conductance between each terminal and ground as a function of time.
    """

    def __init__(self, *, ah, soc, r_ohm=10e-3, rc=(5e-3, 4.0), cable=(1e-3, 30e-6), farad=10e-3,
                 rise_s=5e-3, fault=NEVER, **case):
        super().__init__(**case)
        self.ah, self.soc, self.r_ohm, self.rc, self.cable, self.farad = ah, soc, r_ohm, rc, cable, farad
        self.rise, self.fault = straight((0, 0), (rise_s, 1)), fault
        self.shapes = *self.shapes, self.rise, fault
        self.dc = CELLS * cell(0.5)
        self.scale = np.r_[self.scale, self.va / self.dc, 0.01 * self.dc, self.dc, 1.0]
        self.options["dc"] = "p", "0"

    def circuit(self):
        net = super().circuit()
        net.name = "battery storage"
        for phase in "abc":
            net.add_switch(f"F{phase}", phase, "0", on_ohm=1 / max(self.fault(t) for t in self.fault.times) if self.fault is not NEVER else 1.0, closed=False)
        net.add_battery("B", "bat", "0", open_circuit_v=lambda soc: CELLS * cell(soc), capacity_ah=self.ah,
                        soc=self.soc, r_ohm=self.r_ohm, rc=[self.rc], rise_s=self.rise.times[-1])
        net.add_resistor("Rdc", "bat", "x", self.cable[0]).add_inductor("Ldc", "x", "p", self.cable[1])
        return net.add_capacitor("Cdc", "p", "0", self.farad)

    def inputs(self, t):
        return *super().inputs(t), self.rise(t), self.fault(t)

    def affordable(self, i, level, most):
        """The reference with the reactive current that a bridge voltage of at most ``most`` can hold."""
        x, r, d, level = W * self.l, self.r, i.real, max(level, LOWEST * self.volts)
        # (level + r d - x q)^2 + (x d + r q)^2 = most^2, solved for the smaller q
        a, b, c = x * x + r * r, -2 * level * x, (level + r * d) ** 2 + (x * d) ** 2 - most ** 2
        q = (-b - sqrt(max(b * b - 4 * a * c, 0))) / (2 * a)
        if q <= i.imag:
            return i
        q = min(q, self.limit)
        d = min(abs(d), sqrt(self.limit ** 2 - q * q)) * (1 if d > 0 else -1)
        return complex(d, q)

    def slopes(self, y, grid, p, q, rise, fault, running=True, turning=0.0):
        i_grid, i, v_c = complex(y[0], y[1]), complex(y[2], y[3]), complex(y[4], y[5])
        angle, integral, level, push = y[6], y[7], y[8], complex(y[9], y[10])
        i_b, v_rc, v_dc, soc = *y[11:14], self.soc - y[14]
        v = (v_c + self.damping * (i_grid + i)) / (1 + self.damping * fault)
        slope_grid = (grid - self.grid_r * i_grid - v) / self.grid_l - 1j * turning * i_grid
        slope_c = (v - v_c) / (self.damping * self.c) - 1j * turning * v_c
        (r, c), (cable_r, cable_l) = self.rc, self.cable
        battery = [(rise * CELLS * cell(soc) - v_rc - (self.r_ohm + cable_r) * i_b - v_dc) / cable_l,
                   (i_b - v_rc / r) / c]
        if not running:
            return [slope_grid.real, slope_grid.imag, 0, 0, slope_c.real, slope_c.imag, 0, 0, 0, 0, 0,
                    *battery, i_b / self.farad, i_b / (3600 * self.ah)], v, 0j
        frame = cmath.exp(-1j * angle)
        v_dq, i_dq = v * frame, i * frame
        speed = W + integral + self.pll_kp * v_dq.imag / self.volts
        error = self.affordable(self.reference(p, q, level), level, 0.98 * v_dc / sqrt(3)) - i_dq
        wanted = v_dq + self.kp * error + push + 1j * speed * self.l * i_dq
        bridge = wanted * min(1, v_dc / sqrt(3) / abs(wanted))
        wind = self.ki * error + self.ki / self.kp * (bridge - wanted)
        slope = (bridge / frame - self.r * i - v) / self.l - 1j * turning * i
        drawn = 1.5 * (bridge * i_dq.conjugate()).real / v_dc
        return [slope_grid.real, slope_grid.imag, slope.real, slope.imag, slope_c.real, slope_c.imag, speed - turning,
                self.pll_ki * v_dq.imag / self.volts, (v_dq.real - level) / self.filter_s, wind.real, wind.imag,
                *battery, (i_b - drawn) / self.farad, i_b / (3600 * self.ah)], v, bridge
