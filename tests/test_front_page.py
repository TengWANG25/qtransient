"""Run every example on the front page, without Qiskit, and compare its output."""

import html
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

import qtransient as qt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import closed_loop_converter as converter  # noqa: E402
import first_simulation as first  # noqa: E402

BLOCK = re.compile(r"```python\n(.*?)```\n\n```text\n(.*?)```", re.S)
PAGES = {name: (ROOT / name).read_text(encoding="utf-8")
         for name in ("README.md", "PYPI.md", "docs/control.md", "docs/transformer.md", "docs/line.md",
                      "docs/rectifier.md", "docs/grid_following.md", "docs/battery.md", "docs/models.md",
                      "docs/induction_motor.md", "docs/synchronous_generator.md", "docs/grid_forming.md",
                      "docs/generator_controls.md", "docs/single_phase_motor.md", "docs/steady_start.md",
                      "docs/case_to_circuit.md")}
EXAMPLES = [(name, *pair) for name, text in PAGES.items() for pair in BLOCK.findall(text)]


def test_every_example_shows_its_output():
    for name, text in PAGES.items():
        assert text.count("```python") == sum(page == name for page, *_ in EXAMPLES) > 0


@pytest.mark.parametrize("page, code, expected", EXAMPLES,
                         ids=[f"{page}-{i}" for i, (page, *_) in enumerate(EXAMPLES)])
def test_example_prints_what_the_page_says(page, code, expected):
    # Importing PYPOWER can warn, so only the exit status and the output count.
    done = subprocess.run([sys.executable, "-c", "import sys; sys.modules['qiskit'] = None\n" + code],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == expected.split()


def test_first_example_is_the_same_everywhere():
    code = BLOCK.search(PAGES["README.md"]).group(1)
    assert BLOCK.search(PAGES["PYPI.md"]).group(1) == code
    page = (ROOT / "website/index.html").read_text(encoding="utf-8")
    shown = re.search(r'<pre id="first-example"><code>(.*?)</code></pre>', page, re.S).group(1)
    assert html.unescape(re.sub(r"</?[bi]>", "", shown)).strip() == code.strip()

    # The script behind the figure builds the same circuit from per-kilometre data.
    namespace = {}
    exec(code.split("run = ")[0], namespace)
    ours = {el.name: el for el in first.build_circuit().elements}
    theirs = {el.name: el for el in namespace["net"].elements}
    assert ours.keys() == theirs.keys()
    for name, a in ours.items():
        b = theirs[name]
        assert (a.kind, a.n1, a.n2) == (b.kind, b.n1, b.n2)
        if a.kind == "V":
            assert a.waveform(1e-3) == pytest.approx(b.waveform(1e-3), rel=1e-12)
            assert a.r_series == b.r_series
        else:
            assert a.value == pytest.approx(b.value, rel=1e-12)


def test_converter_example_is_the_same_everywhere():
    code = next(c for c, _ in BLOCK.findall(PAGES["README.md"]) if "def controller" in c)
    page = (ROOT / "website/index.html").read_text(encoding="utf-8")
    shown = re.search(r'<pre id="control-example"><code>(.*?)</code></pre>', page, re.S).group(1)
    assert html.unescape(re.sub(r"</?[bi]>", "", shown)).strip() == code.strip()

    # The script behind the figure has the same circuit and gives the same waveforms.
    namespace = {}
    exec(code, namespace)
    ours, theirs = converter.simulate(), namespace["run"]
    np.testing.assert_allclose(ours.voltages, theirs.voltages, atol=1e-9)
    assert ours.nodes == theirs.nodes and len(ours.events) == len(theirs.events)


def exact_open_end_voltage():
    """Phase a at every 10 us, from the state equations of the ladder.

    Matrix exponentials advance the source current, the node voltages, the line
    currents and a cosine source. No nodal matrix or history term is used.
    """
    n, km = first.SECTIONS, first.LENGTH_KM / first.SECTIONS
    r, l, c = first.OHM * km, first.HENRY * km, first.FARAD * km
    shunt = np.full(n + 1, c)
    shunt[[0, n]] = c / 2
    size = 2 * n + 4  # source current, n + 1 voltages, n line currents, cosine, sine
    cos, sin = size - 2, size - 1
    a = np.zeros((size, size))
    a[0, [0, 1, cos]] = np.array([-first.SOURCE_OHM, -1, first.PEAK]) / first.SOURCE_HENRY
    a[1, 0] = 1 / shunt[0]
    for k in range(n):
        v, i = 1 + k, 2 + n + k
        a[i, [v, v + 1, i]] = 1 / l, -1 / l, -r / l
        a[v, i] -= 1 / shunt[k]
        a[v + 1, i] += 1 / shunt[k + 1]
    a[cos, sin], a[sin, cos] = -2 * np.pi * 60, 2 * np.pi * 60
    step = expm(a * first.DT)
    x = np.zeros(size)
    x[cos] = 1
    volts = [0.0]
    for _ in range(round(first.END / first.DT)):
        x = step @ x
        volts.append(x[1 + n])
    return np.array(volts)


def test_first_simulation_approaches_the_exact_solution():
    exact = exact_open_end_voltage()
    errors = []
    for dt in (first.DT, first.DT / 2, first.DT / 4):
        v = qt.simulate(first.build_circuit(), dt, first.END).v(f"a{first.SECTIONS}")
        errors.append(np.abs(v[::round(first.DT / dt)] - exact).max() / first.PEAK)
        assert np.abs(v).max() == pytest.approx(np.abs(exact).max(), rel=0.01)
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.06
