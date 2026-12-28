"""Check the battery and the DC side of the inverter against differential equations.

Run python examples/validate_battery.py --out benchmark-run from the checkout.
A battery feeds the grid through a cable, a capacitor and the inverter of
examples/validate_grid_following.py. The reference writes all of them as fifteen
differential equations, with both parts of every PI controller and with the
limit that the DC voltage sets to the bridge. SciPy solves them with a tolerance
of 1e-11. The capacitor sees the inverter as a load of constant power, which can
make the DC side unstable. The roots of a quadratic equation tell how fast its
oscillation grows. docs/battery.md explains the cases.
"""
from __future__ import annotations

import argparse
import cmath
import csv
from math import exp, pi, sqrt
from pathlib import Path

import numpy as np

import qtransient as qt
from validate_grid_following import GRID, LOWEST, STEPS, TURN, W, Case, oscillation, reported, straight

CELLS = 200  # in series
HOLD = 0.98  # share of the largest bridge voltage that the current references use
OFF = straight((0, 0))


def cells(soc):
    """Open-circuit voltage of the battery: lithium-ion cells in series."""
    return CELLS * (3.685 - 1.031 * exp(-35 * soc) + 0.2156 * soc - 0.1178 * soc ** 2 + 0.3201 * soc ** 3)


class Storage(Case):
    """The inverter of the other script with a battery, a cable and a capacitor on its DC side.

    ``volts`` is the open-circuit voltage of the battery, as Circuit.add_battery
    takes it, and ``fault`` the conductance from each terminal of the inverter to
    ground as a function of time.
    """

    def __init__(self, *, ah, soc, volts=cells, r_ohm=10e-3, rc=(5e-3, 4.0), cable=(1e-3, 30e-6), farad=10e-3,
                 rise_s=5e-3, fault=OFF, **case):
        super().__init__(**case)
        self.ah, self.soc, self.given, self.fault = ah, soc, volts, fault
        self.r_ohm, self.rc, self.cable, self.farad = r_ohm, rc, cable, farad
        table = None if callable(volts) else np.array(volts, dtype=float).T
        self.curve = volts if table is None else lambda soc: np.interp(soc, *table)
        self.rise = straight((0, 0), (rise_s, 1))
        self.shapes = *self.shapes, self.rise, fault
        self.options["dc"] = "p", "0"
        dc = self.curve(soc)
        self.scale = np.r_[self.scale, self.va / dc, 0.01 * dc, dc, 1.0]

    def circuit(self):
        net = super().circuit()
        net.name = "battery storage"
        net.add_battery("B", "battery", "0", open_circuit_v=self.given, capacity_ah=self.ah, soc=self.soc,
                        r_ohm=self.r_ohm, rc=[self.rc], rise_s=self.rise.times[-1])
        net.add_resistor("Rdc", "battery", "cable", self.cable[0])
        net.add_inductor("Ldc", "cable", "p", self.cable[1])
        if self.fault is not OFF:
            for phase in "abc":
                net.add_switch(f"F{phase}", phase, "0", on_ohm=1 / max(map(self.fault, self.fault.times)), closed=False)
        return net.add_capacitor("Cdc", "p", "0", self.farad)

    def events(self):
        """The switch events that belong to the fault."""
        return [qt.SwitchEvent(t, f"F{phase}", self.fault(t) > 0) for t in self.fault.times[1::2] for phase in "abc"]

    def inputs(self, t):
        return *super().inputs(t), self.rise(t), self.fault(t)

    def affordable(self, i, level, most):
        """The reference with a reactive current that a bridge voltage of at most ``most`` can hold."""
        x, r, d, level = W * self.l, self.r, i.real, max(level, LOWEST * self.volts)
        # (level + r d - x q)^2 + (x d + r q)^2 = most^2 has two solutions. This is the smaller q.
        a, b, c = x * x + r * r, -2 * level * x, (level + r * d) ** 2 + (x * d) ** 2 - most ** 2
        q = (-b - sqrt(max(b * b - 4 * a * c, 0))) / (2 * a)
        if q <= i.imag:
            return i
        q = min(q, self.limit)
        d = min(abs(d), sqrt(self.limit ** 2 - q * q)) * (1 if d > 0 else -1)
        return complex(d, q)

    def slopes(self, y, grid, p, q, rise, fault, running=True, turning=0.0):
        """Like those of the other script. Four more states: battery current, voltage of its RC pair, DC voltage and
        the share of the charge that has left the battery."""
        i_grid, i, v_c = complex(y[0], y[1]), complex(y[2], y[3]), complex(y[4], y[5])
        angle, integral, level, push = y[6], y[7], y[8], complex(y[9], y[10])
        i_b, v_rc, v_dc, soc = *y[11:14], self.soc - y[14]
        v = (v_c + self.damping * (i_grid + i)) / (1 + self.damping * fault)
        slope_grid = (grid - self.grid_r * i_grid - v) / self.grid_l - 1j * turning * i_grid
        slope_c = (v - v_c) / (self.damping * self.c) - 1j * turning * v_c
        (r, c), (cable_r, cable_l) = self.rc, self.cable
        battery = [(rise * self.curve(soc) - v_rc - (self.r_ohm + cable_r) * i_b - v_dc) / cable_l,
                   (i_b - v_rc / r) / c]
        if not running:
            return [slope_grid.real, slope_grid.imag, 0, 0, slope_c.real, slope_c.imag, 0, 0, 0, 0, 0,
                    *battery, i_b / self.farad, i_b / (3600 * self.ah)], v, 0j
        frame, most = cmath.exp(-1j * angle), max(v_dc, 0) / sqrt(3)
        v_dq, i_dq = v * frame, i * frame
        speed = W + integral + self.pll_kp * v_dq.imag / self.volts
        error = self.affordable(self.reference(p, q, level), level, HOLD * most) - i_dq
        wanted = v_dq + self.kp * error + push + 1j * speed * self.l * i_dq
        share = wanted / max(most, abs(wanted), 1e-9)
        bridge = share * most
        wind = self.ki * (error + (bridge - wanted) / self.kp)  # the integral part does not wind up
        slope = (bridge / frame - self.r * i - v) / self.l - 1j * turning * i
        drawn = sqrt(3) / 2 * (share * i_dq.conjugate()).real  # so v_dc * drawn is the power 3/2 Re(bridge * conj(i))
        return [slope_grid.real, slope_grid.imag, slope.real, slope.imag, slope_c.real, slope_c.imag, speed - turning,
                self.pll_ki * v_dq.imag / self.volts, (v_dq.real - level) / self.filter_s, wind.real, wind.imag,
                *battery, (i_b - drawn) / self.farad, i_b / (3600 * self.ah)], v, bridge

    def solve(self, times, tolerance=1e-11, waits=True):
        """Like that of the other script, with the DC side. The currents are those of the inverter."""
        out = super().solve(times, tolerance, waits)
        s = out["states"]
        amps = s[:, 2] + 1j * s[:, 3] - (out["volts"] - s[:, 4] - 1j * s[:, 5]) / self.damping
        turns = 1 / np.array([1, TURN, TURN.conjugate()])[:, None]
        return {**out, "currents": (amps * turns).real, "battery": s[:, 11], "dc": s[:, 13], "soc": self.soc - s[:, 14]}


def found(run, times):
    """What the package gives at these times, like Storage.solve."""
    k = np.rint(times / run.t[1]).astype(int)
    return {**reported(run, times), "battery": run.i("B")[k], "dc": run.v("p")[k], "soc": run.signals["B.soc"][k]}


# ----------------------------------------------------------------- the cases
LATER = (0, 0), (10e-3, 0), (30e-3, 1)  # the voltage of the grid rises after that of the DC side
ACTIVE, REACTIVE = straight((0, 0), (60e-3, 0), (70e-3, 0.8)), straight((0, 0), (120e-3, 0), (125e-3, 0.3))
SWELL = straight(*LATER, (160e-3, 1), (165e-3, 1.12), (260e-3, 1.12), (265e-3, 1))
SHORT = 150.01234e-3, 200.03456e-3, 50.0  # s, s, S: the terminals are shorted between two samples
CASES = {
    "almost empty battery": Storage(ah=0.5, soc=0.25, end=0.36, size=(straight(*LATER), SWELL, SWELL),
                                    p=ACTIVE, q=REACTIVE),
    "short circuit": Storage(ah=1000, soc=0.1, end=0.3, size=(straight(*LATER),) * 3, p=ACTIVE, q=REACTIVE,
                             fault=straight((0, 0), (SHORT[0], 0), (SHORT[0], SHORT[2]),
                                            (SHORT[1], SHORT[2]), (SHORT[1], 0))),
}
QUANTITIES = {"currents": ("phase current", "A"), "volts": ("voltage", "V"), "hz": ("frequency of the loop", "Hz"),
              "bridge": ("bridge voltage", "V"), "dc": ("DC voltage", "V"), "battery": ("battery current", "A"),
              "soc": ("state of charge", "%")}


def rows(steps=STEPS):
    """Largest errors of the package against the differential equations."""
    out = []
    for name, case in CASES.items():
        times = GRID * np.arange(1, round(case.end / GRID) + 1)
        exact = case.solve(times)
        for dt in steps:
            run = qt.simulate(case.circuit(), dt, case.end, events=case.events())
            ours = found(run, times)
            for key, (quantity, unit) in QUANTITIES.items():
                scale = 100 if unit == "%" else 1
                out.append(dict(case=name, reference="differential equations", quantity=quantity, unit=unit, dt_s=dt,
                                max_error=scale * float(np.abs(ours[key] - exact[key]).max()),
                                peak=scale * float(np.abs(exact[key]).max()), solves=run.solver["solves"]))
    return out


# ------------------------------------------------------- a load of constant power
POWERS = (0.1e6, 0.4e6, 0.7e6)  # W
CABLE = 1e-3, 100e-6
LINK = 5e-3  # F


def constant_power(power):
    """The set-point rises smoothly. The DC side still swings a little from the start."""
    def smooth(t):
        x = min(max((t - 100e-3) / 80e-3, 0.0), 1.0)
        return power / 1e6 * x * x * (3 - 2 * x)
    smooth.times = 100e-3, 180e-3
    return Storage(ah=1000, soc=0.5, end=0.225, cable=CABLE, farad=LINK, rc=(1e-9, 1.0), p=smooth)


def dc_roots(case, power, volts):
    """Exponents of the DC side with an inverter that draws ``power`` at ``volts`` whatever the voltage does.

    L di/dt = E - R i - v and C dv/dt = i - power / v, for small changes around volts.
    """
    r, (extra, henry), g = case.r_ohm + case.cable[0], (0, case.cable[1]), power / volts ** 2
    return np.roots([1, r / henry - g / case.farad, (1 - r * g) / (henry * case.farad)])


def stability_rows(steps=STEPS, powers=POWERS):
    """Growth rates and frequencies of the oscillation of the DC voltage, from the roots and from runs."""
    out = []
    for power in powers:
        case = constant_power(power)
        for dt in steps:
            run, every = qt.simulate(case.circuit(), dt, case.end), round(200e-6 / dt)
            late = slice(round(185e-3 / dt), None, every)
            t, v = run.t[late], run.v("p")[late]
            drawn = float(np.mean(v * run.i("PV.dc")[late]))
            exact = max(dc_roots(case, drawn, float(v.mean())), key=lambda s: s.imag)
            ours = oscillation(t, v, exact)
            out.append(dict(power_w=power, dt_s=dt, growth_roots=exact.real, growth_run=ours.real,
                            hz_roots=exact.imag / (2 * pi), hz_run=ours.imag / (2 * pi)))
    return out


def study():
    """Rows for both files. Raise an error if a result is not second order in the time step."""
    found = rows()
    for key in dict.fromkeys((r["case"], r["quantity"]) for r in found):
        first, *_, last = (r for r in found if (r["case"], r["quantity"]) == key)
        # Second order would divide the error by the square of this ratio.
        if last["max_error"] > first["max_error"] / (first["dt_s"] / last["dt_s"]) ** 1.5:
            raise ArithmeticError(f"{', '.join(key)}: error {first['max_error']:.3g} at {first['dt_s']:g} s, "
                                  f"but still {last['max_error']:.3g} at {last['dt_s']:g} s")
    return found, stability_rows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    errors, growth = study()
    for name, table in (("battery.csv", errors), ("battery_stability.csv", growth)):
        with (args.out / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in table)
    for r in errors:
        print(f"{r['case']:22s} {r['quantity']:22s} dt {r['dt_s'] * 1e6:3g} us  "
              f"error {r['max_error']:9.3g} of {r['peak']:.4g} {r['unit']}")
    for r in growth:
        print(f"{r['power_w'] / 1e3:g} kW  dt {r['dt_s'] * 1e6:3g} us  growth rate {r['growth_run']:7.2f} 1/s "
              f"(roots {r['growth_roots']:7.2f}), frequency {r['hz_run']:.1f} Hz (roots {r['hz_roots']:.1f})")
    print(f"Saved {args.out / 'battery.csv'} and {args.out / 'battery_stability.csv'}")


if __name__ == "__main__":
    main()
