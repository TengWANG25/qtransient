"""Scheduling, topology and residual-control regressions."""
import numpy as np
import pytest

import qtransient as qt
from qtransient.switching import (
    ResistanceEvent, SwitchEvent, simulate_switched, switched_voltage_gain,
)


def divider(source=10.):
    c = qt.Circuit()
    c.add_voltage_source("V", "in", "0", source)
    c.add_resistor("feed", "in", "x", 2)
    c.add_resistor("load", "x", "0", 2)
    return c


def test_multiple_edges_per_step_with_partial_final_step():
    sampled = []
    c = divider(lambda t: sampled.append(t) or 10.)
    events = [SwitchEvent(.8, "feed", True), SwitchEvent(0, "feed", False),
              ResistanceEvent(.2, "feed", 3), SwitchEvent(1.25, "load", False)]
    g = switched_voltage_gain(c, 1., 2.5, events, "x", align_events=True)
    assert sampled == []
    r = simulate_switched(c, 1., 2.5, reversed(events), align_events=True,
                          accuracy=qt.VoltageTolerance("x", 1e-8))
    np.testing.assert_array_equal(r.t, [0., .2, .8, 1., 1.25, 2., 2.5])
    np.testing.assert_array_equal(sampled, r.t[1:])
    np.testing.assert_allclose(r.v("x"), [0., 0., 0., 4., 4., 10., 10.])
    np.testing.assert_array_equal(r.i("feed")[:3], 0.)
    np.testing.assert_array_equal(r.i("load")[-2:], 0.)
    np.testing.assert_allclose(g.step_ohm, [0., 2., 2., 1.2, 1.2, 3., 3.])
    np.testing.assert_array_equal(g.step_ohm, r.accuracy.gain.step_ohm)
    assert g.peak_ohm == pytest.approx(3.)
    assert not g.step_ohm.flags.writeable
    assert r.accuracy.met and not np.any(r.accuracy.refinements)
    assert c.element("feed").value == 2.
    assert r.solver["segments"][0]["switches_closed"] == {"feed": False}


def test_simultaneous_break_and_make_do_not_create_an_intermediate_island():
    c = divider()
    events = [SwitchEvent(0, "load", False), SwitchEvent(.15, "feed", False),
              SwitchEvent(.15, "load", True)]
    r = simulate_switched(c, .1, .3, events, align_events=True)
    np.testing.assert_allclose(r.v("x"), [0., 10., 10., 0., 0.])
    assert r.solver["solves"] == 4
    with pytest.raises(ValueError, match=r"t=0\.15 s.*x.*singular"):
        simulate_switched(c, .1, .3, events[:-1], align_events=True)


def test_coincident_off_grid_edges_are_grouped_before_checking_connectivity():
    c = divider()
    move = [SwitchEvent(0, "load", False), SwitchEvent(.3, "feed", False),
            SwitchEvent(.1 + .2, "load", True)]
    run = simulate_switched(c, .2, .6, reversed(move), align_events=True)
    np.testing.assert_allclose(run.t, [0, .2, .3, .4, .6])
    np.testing.assert_allclose(run.v("x"), [0, 10, 10, 0, 0])
    with pytest.raises(ValueError, match="duplicate"):
        simulate_switched(c, .2, .6, move + [SwitchEvent(.3, "load", True)],
                          align_events=True)
    with pytest.raises(ValueError, match="before"):
        simulate_switched(c, .2, .1 + .2, [SwitchEvent(.3, "load", False)],
                          align_events=True)


def test_grid_roundoff_and_first_partial_step():
    a = simulate_switched(divider(), .1, .4, [SwitchEvent(.3, "feed", False)],
                          align_events=True)
    np.testing.assert_array_equal(a.t, np.arange(5) * .1)
    np.testing.assert_allclose(a.v("x"), [0., 5., 5., 5., 0.])
    b = simulate_switched(divider(), 1., .2, [SwitchEvent(.1, "feed", False)],
                          align_events=True)
    np.testing.assert_allclose(b.v("x"), [0., 5., 0.])


@pytest.mark.parametrize("event", [
    lambda: SwitchEvent(-.01, "feed", False),
    lambda: SwitchEvent(float("nan"), "feed", True),
    lambda: SwitchEvent(0, "", True),
    lambda: SwitchEvent(0, "feed", "False"),
    lambda: SwitchEvent(0, "feed", 1),
    lambda: SwitchEvent(0, "feed", False, at_current_zero=1),
    lambda: SwitchEvent(0, "feed", True, at_current_zero=True),
    lambda: SwitchEvent(0, "feed", False, True),
])
def test_invalid_switch_arguments(event):
    with pytest.raises((TypeError, ValueError)):
        event()


def test_invalid_schedules_and_limits():
    c = divider()
    opening = SwitchEvent(.3, "feed", False)
    with pytest.raises(ValueError, match="duplicate"):
        simulate_switched(c, .1, .4, [opening, ResistanceEvent(.1 * 3, "feed", .5)])
    with pytest.raises(ValueError, match="before"):
        simulate_switched(c, .1, .3, [opening], align_events=True)
    with pytest.raises(TypeError, match="SwitchEvent"):
        simulate_switched(c, .1, .3, [None])
    with pytest.raises(ValueError, match="needs qtransient.simulate"):
        simulate_switched(c, .1, .4, [SwitchEvent(.3, "feed", False, at_current_zero=True)])
    with pytest.raises(TypeError, match="align_events"):
        simulate_switched(c, .1, .3, [], align_events="yes")
    with pytest.raises(ValueError, match="unknown node"):
        switched_voltage_gain(c, .1, .3, [], "in")
    with pytest.raises(ValueError, match="positive"):
        switched_voltage_gain(c, .1, .3, [], "x").residual_limit_a(0)
    with pytest.raises(ValueError, match="refine_iters"):
        simulate_switched(c, .1, .3, [], qt.DiagonalScaling(qt.HHLSolver(6, refine_iters=1)),
                          accuracy=qt.VoltageTolerance("x", .01))


class Inexact(qt.LinearSolver):
    """Inject a controllable multiplicative solve error."""

    def __init__(self, factor):
        self.factor = factor

    def prepare(self, A):
        self.A = A.toarray()

    def solve(self, b):
        return self.factor * np.linalg.solve(self.A, b)


def test_refinement_and_failed_corrections_are_counted_in_physical_units():
    c = divider()
    events = [SwitchEvent(.1, "load", False)]
    target = qt.VoltageTolerance("x", .008, max_refinements=5, on_failure="raise")
    r = simulate_switched(c, .1, .3, events, qt.DiagonalScaling(Inexact(.9)), accuracy=target)
    np.testing.assert_array_equal(r.accuracy.refinements, [0, 3, 3, 3])
    assert r.accuracy.residual_limit_a == pytest.approx(.004)
    np.testing.assert_allclose(r.residual_inf_a[1:], .0005)
    assert r.accuracy.met
    with pytest.raises(RuntimeError, match="step 1"):
        simulate_switched(c, .1, .3, events, Inexact(0), accuracy=target)
    with pytest.warns(RuntimeWarning, match="unconfirmed"):
        fail = simulate_switched(c, .1, .3, events, Inexact(0),
                                 accuracy=qt.VoltageTolerance("x", .01))
    assert not fail.accuracy.met
    np.testing.assert_array_equal(fail.accuracy.unmet_steps, [1, 2, 3])
    np.testing.assert_array_equal(fail.accuracy.refinements, [0, 1, 1, 1])
    assert fail.accuracy.error_bound_v == pytest.approx(10.)
