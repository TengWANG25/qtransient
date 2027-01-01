"""Turn the guides, the tutorials and the docstrings of the package into web pages.

tools/build_docs.py calls write_pages. The pages also work without a server, so all links
between them are relative, and links to other files of the repository go to GitHub.
"""

from __future__ import annotations

import base64
import html
import inspect
import json
import posixpath
import re
import struct
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin
from pygments.lexers import get_lexer_by_name
from pygments.token import Comment, Keyword, Operator, String

import qtransient as qt

ROOT = Path(__file__).resolve().parents[1]
WEBSITE = ROOT / "website"
GITHUB = "https://github.com/TengWANG25/qtransient"

# Every guide belongs to one group. The names are those in the navigation. Names that end in
# .html are other pages of the site.
GUIDES = {
    "Simulation": {
        "control": ("Events, controls and diodes",
                    "Change a circuit during a run with breakers, relays and digital controllers"),
        "steady_start": ("Start in steady state", "Begin a run at the operating point of a power flow"),
        "models": ("User-defined models", "Write the equations of a device in Python"),
        "statistical_switching": ("Statistical switching",
                                  "Peak overvoltages over many closing angles, and quantum amplitude estimation"),
        "switching": ("First-order switching loop", "The older loop, which also accepts quantum solvers"),
    },
    "Network elements": {
        "line": ("Transmission lines", "Travelling waves on one conductor or three phases"),
        "transformer": ("Three-phase transformers", "From nameplate data, in every vector group"),
        "mutual": ("Magnetically coupled inductors", "Two or more windings with mutual inductances"),
    },
    "Machines and loads": {
        "synchronous_generator": ("Synchronous generators", "With exciter, governor and turbine or engine"),
        "generator_controls": ("Exciters, governors and stabilizers",
                               "The models of PSS/E, and saturation of the core"),
        "induction_motor": ("Induction motors", "With one or two cages, their shaft and load"),
        "single_phase_motor": ("Single-phase motors", "Air conditioners that stall and delay the voltage recovery"),
        "composite_load": ("Composite loads", "Motors, air conditioners and electronics behind a substation"),
        "data_center": ("Data centers", "Power supplies that change to their batteries, and cooling"),
    },
    "Converters and storage": {
        "grid_following": ("Grid-following inverters", "Phase-locked loop, current control, current limit and filter"),
        "grid_forming": ("Grid-forming inverters", "Droop control, islands and load sharing"),
        "battery": ("Batteries and the DC side", "State of charge, and limits from the DC voltage"),
        "rectifier": ("Diode rectifiers", "For one or three phases, with or without snubbers"),
        "inverter": ("Three-phase PWM inverter", "A switched bridge with a delta or wye load"),
    },
    "Power flow and grid data": {
        "power_flow": ("AC and DC power flow", "Newton and fast decoupled methods"),
        "case_to_circuit": ("From a power flow case to a circuit", "Study a fault in a known grid"),
        "psse": ("PSS/E files", "Read RAW and DYR files, and write RAW files"),
        "synthetic": ("Synthetic meshes", "Networks of any size with a known solution"),
    },
    "Validation": {
        "validation.html": ("All comparisons", "Largest differences from exact solutions and other programs"),
        "validation": ("Continuous-time solutions", "Six runs against matrix exponentials"),
        "pscad": ("PSCAD/EMTDC", "Nine runs of a line and an RLC circuit"),
        "spice": ("ngspice", "The line and the feeder fault"),
        "inverter_spice": ("PWM inverter in ngspice", "Currents of the three delta windings"),
        "mesh_validation": ("Hybrid power flow in PYPOWER", "Flows at both ends of every branch"),
        "replication": ("Replication protocol", "Repeat three results on your computer"),
    },
    "Quantum linear solvers": {
        "quantum.html": ("Results", "Recorded runs of HHL to explore in the browser"),
        "quantum_solvers": ("Overview of the studies", "HHL, VQLS and QSVT in EMT and power flow runs"),
        "linear_systems": ("Test systems for solvers", "Score any solver on 14 systems from power system simulations"),
        "benchmarking": ("Benchmarking a solver", "Compare solvers at one node, with and without scaling"),
        "accuracy": ("Voltage error bounds", "How a solver error limits the error of a voltage"),
        "switched_accuracy": ("Error bounds with switching", "The same for circuits that change during a run"),
        "signed_hhl": ("HHL for indefinite matrices", "Eigenvalues of both signs, and Newton matrices"),
        "qsvt": ("Quantum singular value transformation", "The solver of NWQLib, without clock qubits"),
        "hhl_krylov": ("HHL in a Krylov solver", "What one HHL solve saves on 44 large networks"),
        "large_networks": ("Networks with 16,384 buses", "Eight unknowns for HHL, the others for sparse LU"),
        "readout": ("Readout with finite shots", "Estimate one signed voltage with its confidence interval"),
        "readout_spice": ("Reference voltages for the readout", "The RC ramp in ngspice and in closed form"),
        "one_line_flow": ("Readout of one line flow", "What a single number costs on 44 large networks"),
        "feedback": ("Shot budgets for refinement", "Controllers that choose the number of measurements"),
        "measurement": ("Basis probabilities of HHL", "An experimental interface for samplers"),
        "hardware": ("Simulated device noise", "A five-qubit circuit with the noise of two devices"),
    },
    "Project": {
        "api_compatibility": ("Migration to version 1.0", "What changed since 0.3.0, and which parts are experimental"),
        "changelog.html": ("Changelog", "What is new in each version"),
        "roadmap.html": ("Roadmap", "Planned work"),
        "contributing.html": ("Contributing", "Tests, bug reports and new models"),
        "maintainers": ("Release process", "How a new version gets to PyPI"),
        "license.html": ("License", "MIT license"),
    },
}
TUTORIALS = {
    "01_line": ("Line energization", "Voltage traces of sparse LU and HHL on a line with two sections"),
    "02_accuracy": ("Adaptive refinement", "Corrections that a voltage tolerance needs in each step"),
    "03_power_flow": ("IEEE 118-bus power flow", "Bus angles, and the power mismatch behind a convergence flag"),
    "04_solver_study": ("Scaling and validation", "Number of HHL calls, and a continuous-time reference"),
    "05_fault_clearing": ("Fault clearing", "Voltage of a feeder against its piecewise continuous solution"),
    "06_inverter": ("Three-phase PWM inverter", "Unbalanced delta load with three coupled windings"),
    "07_readout": ("Signed voltage readout", "Shot uncertainty and bias when the current reverses"),
    "08_scaling": ("Large synthetic networks", "Classical work behind a quantum subproblem with eight unknowns"),
    "09_hardware": ("Device noise and voltage error", "Three sources of error in archived counts"),
}
PAGES = {  # path in the repository: path on the site
    **{f"docs/{name}.md": f"guides/{name}.html" for group in GUIDES.values() for name in group if "." not in name},
    **{f"notebooks/{name}.ipynb": f"tutorials/{name}.html" for name in TUTORIALS},
    "notebooks/README.md": "tutorials/index.html", "CHANGELOG.md": "changelog.html", "ROADMAP.md": "roadmap.html",
    "CONTRIBUTING.md": "contributing.html", "LICENSE": "license.html",
}
TOP = {"guides/index.html": "Guides", "tutorials/index.html": "Tutorials", "api.html": "API",
       "validation.html": "Validation", "quantum.html": "Quantum solvers", GITHUB: "GitHub"}

markdown = MarkdownIt("commonmark").enable(["table", "strikethrough"]).use(
    dollarmath_plugin, allow_space=False, allow_digits=False, double_inline=True)
esc = html.escape
UNIT = re.compile(r"(?<=\d) (?=(?:[nmµkMG]?(?:V|A|W|VA|var|Hz|s|m|Ω|F|H|N|J)|[pf]s|pu|per unit|rpm|hp|GB|KiB|degrees|"
                  r"million|°[CF]|%)(?!\w))")


def glued(text):
    """Text in which no line can end between a number and its unit."""
    return UNIT.sub("\u00a0", text)


def slug(text, used):
    """Anchor of a heading, as GitHub forms it. Repeated headings get a number."""
    base = re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")
    name, n = base, 0
    while name in used:
        n += 1
        name = f"{base}-{n}"
    used.add(name)
    return name


def place(name):
    """Path on the site of an entry of GUIDES or TUTORIALS."""
    return name if name.endswith(".html") else f"{'tutorials' if name in TUTORIALS else 'guides'}/{name}.html"


def between(page, target):
    """Relative link from one page to another file of the site."""
    return posixpath.relpath(target, posixpath.dirname(page) or ".")


def color(code, language):
    """Keywords, strings and comments of a listing as HTML."""
    lexer = get_lexer_by_name({"": "text", "sh": "bash"}.get(language, language), stripnl=False)
    out = []
    for kind, text in lexer.get_tokens(code):
        name = ("k" if kind in Keyword and kind not in Keyword.Constant or kind in Operator.Word else
                "q" if kind in String else "r" if kind in Comment else "")
        out.append(f'<span class="{name}">{esc(text, quote=False)}</span>' if name and text.strip() else
                   esc(text, quote=False))
    return "".join(out).rstrip("\n")


def listing(code, language="python", output=False):
    return (f'<div class="code{" output" if output else ""}"><pre tabindex="0"><code>'
            f'{color(code, "text" if output else language)}</code></pre></div>\n')


def png_size(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("expected a PNG file")
    return struct.unpack(">II", data[16:24])


class Text:
    """One Markdown text as HTML, with its headings and what the search finds in it."""

    def __init__(self, text, source, page):
        self.source, self.page = source, page
        self.used, self.figures = set(), 0
        self.toc = []  # (level, anchor, HTML of the heading)
        self.sections = []  # [anchor, heading, text]
        self.title = ""
        self.formulas = False
        self.html = self.blocks(markdown.parse(text))

    def link(self, target):
        """HTML attributes of a link in the source file."""
        url = urlsplit(target)
        if url.scheme or url.netloc or not url.path:
            return f'href="{esc(target)}"'
        path = posixpath.normpath(posixpath.join(posixpath.dirname(self.source), unquote(url.path)))
        end = f"#{url.fragment}" if url.fragment else ""
        if path in PAGES:
            return f'href="{esc(between(self.page, PAGES[path]) + end)}"'
        kind = "tree" if (ROOT / path).is_dir() else "blob"
        if path == ".":
            return f'href="{GITHUB}"'
        if not (ROOT / path).exists():
            raise ValueError(f"{self.source} links to {target}, which does not exist")
        # site.js opens the copy in files/ if the site is read from a folder
        return f'href="{GITHUB}/{kind}/main/{esc(path + end)}" data-file="{esc(between(self.page, "files/" + path))}"'

    def inline(self, tokens):
        out = []
        for t in tokens:
            if t.type == "text":
                out.append(re.sub(r"https?://[^\s<>\"]*[^\s<>\".,;:)]", r'<a href="\g<0>">\g<0></a>',
                                  esc(glued(t.content), quote=False)))
            elif t.type == "code_inline":
                out.append(f"<code>{esc(t.content, quote=False)}</code>")
            elif t.type in ("softbreak", "hardbreak"):
                out.append("\n" if t.type == "softbreak" else "<br>\n")
            elif t.type.startswith("math_inline"):
                self.formulas = True
                out.append(f'<span class="math">{esc(t.content, quote=False)}</span>')
            elif t.type == "link_open":
                out.append(f"<a {self.link(t.attrGet('href'))}>")
            elif t.type == "image":
                out.append(self.image(t))
            elif t.type.endswith(("_open", "_close")) and t.tag in ("em", "strong", "s", "a"):
                out.append(f"<{'/' if t.nesting < 0 else ''}{t.tag}>")
            else:
                raise ValueError(f"{self.source}: no HTML for {t.type}")
        return "".join(out)

    def image(self, token):
        path = posixpath.normpath(posixpath.join(posixpath.dirname(self.source), unquote(token.attrGet("src"))))
        width, height = png_size((ROOT / path).read_bytes())
        return (f'<img src="{esc(between(self.page, "files/" + path))}" width="{width // 2}" height="{height // 2}" '
                f'alt="{esc(token.content)}" loading="lazy">')

    def figure(self, picture, caption):
        self.figures += 1
        source = re.search(r'src="([^"]+)"', picture)[1]
        return (f'<figure><a href="{source}">{picture}</a><figcaption aria-hidden="true">Fig. {self.figures}. '
                f"{esc(caption, quote=False)}</figcaption></figure>\n")

    def note(self, text):
        """Keep a text for the search, without the marks of Markdown."""
        if self.sections:
            text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
            self.sections[-1][2] += " " + re.sub(r"\*\*|[`$]|(?<!\w)\*|\*(?!\w)", "", text)

    def blocks(self, tokens):
        out, skip, tight = [], -1, []
        for k, t in enumerate(tokens):
            if k <= skip:
                continue
            if t.type == "heading_open":
                level, line = int(t.tag[1]), tokens[k + 1]
                plain = "".join(c.content for c in line.children if c.type in ("text", "code_inline", "softbreak")
                                or c.type.startswith("math"))
                anchor, body = slug(plain, self.used), self.inline(line.children)
                self.sections.append([anchor, plain, ""])
                if level == 1:
                    self.title = self.title or plain
                    out.append(f'<h1 id="{esc(anchor)}">{body}</h1>\n')
                else:
                    self.toc.append((level, anchor, re.sub(r"</?a\b[^>]*>", "", body)))
                    out.append(f'<h{level} id="{esc(anchor)}"><a href="#{esc(anchor)}">{body}</a></h{level}>\n')
                skip = k + 2
            elif t.type == "paragraph_open":
                line, skip = tokens[k + 1], k + 2
                self.note(line.content)
                only = line.children[0] if len(line.children) == 1 else None
                if only is not None and only.type == "image":
                    out.append(self.figure(self.image(only), only.content))
                elif t.hidden:
                    out.append(self.inline(line.children) + "\n")
                else:
                    out.append(f"<p>{self.inline(line.children)}</p>\n")
            elif t.type == "fence" or t.type == "code_block":
                if self.sections:
                    self.sections[-1][2] += " " + t.content
                out.append(listing(t.content, t.info.strip(), t.info.strip() == "text"))
            elif t.type.startswith("math_block"):
                self.formulas = True
                out.append(f'<div class="math">{esc(t.content.strip(), quote=False)}</div>\n')
            elif t.type == "table_open":
                end = next(j for j in range(k, len(tokens)) if tokens[j].type == "table_close")
                out.append(self.table(tokens[k:end]))
                skip = end
            elif t.type == "hr":
                out.append("<hr>\n")
            elif t.type in ("bullet_list_open", "ordered_list_open", "list_item_open", "blockquote_open"):
                start = t.attrGet("start")
                out.append(f'<{t.tag}{f" start={start}" if start else ""}>')
                tight.append(t.tag)
            elif t.type in ("bullet_list_close", "ordered_list_close", "list_item_close", "blockquote_close"):
                out.append(f"</{tight.pop()}>\n")
            else:
                raise ValueError(f"{self.source}: no HTML for {t.type}")
        return "".join(out)

    def table(self, tokens):
        rows, row, right = [], None, []
        for k, t in enumerate(tokens):
            if t.type == "tr_open":
                row = []
                rows.append(row)
            elif t.type in ("th_open", "td_open"):
                line = tokens[k + 1]
                self.note(line.content)
                row.append((line.content.strip(), self.inline(line.children)))
                if t.tag == "th":
                    right.append("right" in str(t.attrGet("style")))
        # A column is aligned to the right if the source says so or if it has only numbers
        number = re.compile(r"(?:under |about |[~<] ?)?[-−+±]?[\d.,]+(?:e[-+]?\d+)?"
                            r"(?: ?(?:[%°]|per unit|[kMG]?N m|[a-zA-ZµΩ/]{1,7}))?$|[-–—]?$")
        right = [r or len(rows) > 2 and all(number.match(re.sub(r"[*`]", "", row[c][0])) for row in rows[1:])
                 for c, r in enumerate(right)]

        def cells(row, tag):
            out = []
            for c, (source, body) in enumerate(row):
                name = "num" if right[c] else "key" if c == 0 and len(source) < 15 else ""
                out.append(f'<{tag}{f" class={name}" if name else ""}>{body}</{tag}>')
            return "".join(out)

        body = "\n".join(f"<tr>{cells(r, 'td')}</tr>" for r in rows[1:])
        return (f'<div class="table" tabindex="0"><table><thead><tr>{cells(rows[0], "th")}</tr></thead><tbody>\n'
                f"{body}</tbody></table></div>\n")


# ---------------------------------------------------------------- parts of a page

def shell(page, title, body, *, kind="", description="", formulas=False, scripts=()):
    """The whole HTML document of a page."""
    root = "../" * page.count("/")
    current = {"guides": "guides/index.html", "tutorials": "tutorials/index.html"}.get(page.split("/")[0], page)
    top = []
    for target, name in TOP.items():
        here = ' aria-current="true"' if target == current else ""
        top.append(f'<li><a href="{target if "://" in target else root + target}"{here}>{name}</a></li>')
    head = "".join(f'<script defer src="{root}{name}"></script>\n' for name in scripts)
    if formulas:
        head = (f'<link rel="stylesheet" href="{root}katex/katex.min.css">\n'
                f'<script defer src="{root}katex/katex.min.js"></script>\n' + head)
    values = dict(title=esc(title if title == "qtransient" else f"{title} | qtransient", quote=False), head=head,
                  root=root, kind=kind, body=body, top="\n".join(top), version=qt.__version__,
                  description=esc(description or title))
    text = (WEBSITE / "page.html").read_text(encoding="utf-8")
    text = re.sub(r"\{\{(\w+)\}\}", lambda m: values.get(m[1], m[0]), text)
    return re.sub(r"\{\{(root|version)\}\}", lambda m: values[m[1]], text)


def tree(page):
    """Navigation with all guides, or with all functions beside the reference."""
    if page == "api.html":
        links = {group: [f'<li><a href="#{name}">{name.rpartition(".")[2]}</a></li>' for name in names]
                 for group, names in REFERENCE.items()}
        return '<nav class="tree" aria-label="Functions and classes">' + "\n".join(
            f"<h2>{group}</h2>\n<ul>{''.join(items)}</ul>" for group, items in links.items()) + "</nav>\n"
    tutorials = page.startswith("tutorials/")
    out = [f'<nav class="tree" aria-label="{"Tutorials" if tutorials else "Guides"}">']
    for group, entries in ({"Tutorials": TUTORIALS} if tutorials else GUIDES).items():
        out.append(f"<h2>{group}</h2>\n<ul>")
        for name, (label, _) in entries.items():
            target = place(name)
            here = ' aria-current="page"' if page == target else ""
            out.append(f'<li><a href="{between(page, target)}"{here}>{label}</a></li>')
        out.append("</ul>")
    return "\n".join(out) + "</nav>\n"


def contents(toc):
    """List of the headings of the second and third level."""
    out, inner = [], False
    for level, anchor, name in toc:
        if level > 3:
            continue
        if level == 3 and not inner and out:
            out[-1] = out[-1][:-5] + "<ul>"
            inner = True
        elif level == 2 and inner:
            out.append("</ul></li>")
            inner = False
        out.append(f'<li><a href="#{esc(anchor)}">{name}</a></li>')
    if inner:
        out.append("</ul></li>")
    return "<ul>" + "\n".join(out) + "</ul>"


def article(page, text, after=""):
    """Navigation, text and list of headings side by side."""
    toc = contents(text.toc) if len(text.toc) > 1 and page != "api.html" else ""
    first, _, rest = text.html.partition("</h1>\n")
    small = f'<details class="onpage"><summary>On this page</summary>{toc}</details>\n' if toc else ""
    large = f'<div class="toc"><nav aria-label="On this page"><h2>On this page</h2>{toc}</nav></div>' if toc else ""
    return (f'<div class="layout">\n{tree(page)}<main id="main"><article>\n{first}</h1>\n{small}{rest}{after}'
            f"</article></main>\n{large}</div>")


def neighbors(page, order):
    """Links to the guide before and after this one."""
    k = [target for target, _ in order].index(page)
    out = []
    if k:
        out.append(f'<a href="{between(page, order[k - 1][0])}"><small>Previous</small>{order[k - 1][1]}</a>')
    if k + 1 < len(order):
        out.append(f'<a class="on" href="{between(page, order[k + 1][0])}"><small>Next</small>{order[k + 1][1]}</a>')
    return f'<nav class="next" aria-label="Neighboring pages">{"".join(out)}</nav>\n'


# ---------------------------------------------------------------- notebooks

def notebook(path):
    """Markdown cells, code and saved output of a notebook as one Markdown text and its pictures."""
    pictures, parts = [], []
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            parts.append(source)
            continue
        parts.append(f"```python\n{source}\n```")
        printed = "".join("".join(out["text"]) for out in cell["outputs"] if out["output_type"] == "stream")
        if printed:
            parts.append("```text\n" + printed.rstrip("\n") + "\n```")
        for out in cell["outputs"]:
            if "image/png" in out.get("data", {}):
                parts.append(f"PICTURE{len(pictures)}")
                pictures.append(base64.b64decode(out["data"]["image/png"]))
    return "\n\n".join(parts), pictures


# ---------------------------------------------------------------- charts of the front page

def thin(t, v, buckets):
    """Keep the lowest and the highest sample of every bucket, so that no peak gets lost."""
    edges = np.linspace(0, len(t), buckets + 1).astype(int)
    keep = {0, len(t) - 1}
    for a, b in zip(edges, edges[1:]):
        if b > a:
            keep |= {a + int(v[a:b].argmin()), a + int(v[a:b].argmax())}
    keep = sorted(keep)
    return t[keep], v[keep]


def chart(label, t, phases, *, size, xticks, yticks, xlabel, ylabel, marks=(), notes=()):
    """Three phases over time as SVG, with ticks that point inwards as in a drafted figure."""
    (w, h), left, top, bottom = size, 46, 24, 40
    x0, x1, step = t[0], t[-1], yticks[1] - yticks[0]
    y0, y1 = yticks[0] - 0.7 * step, yticks[-1] + 0.7 * step
    x = lambda v: left + (w - left - 2) * (v - x0) / (x1 - x0)  # noqa: E731
    y = lambda v: h - bottom - (h - bottom - top) * (v - y0) / (y1 - y0)  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}">',
           f'<path class="axis" d="M{left} {top}H{w - 2}V{h - bottom}H{left}z'
           + "".join(f"M{x(v):.1f} {h - bottom}v-6" for v in xticks if x0 < v < x1 - 1e-9)
           + "".join(f"M{left} {y(v):.1f}h6" for v in yticks if y0 < v < y1) + '"/>']
    out += [f'<text class="xt" x="{x(v):.1f}" y="{h - bottom + 17}" text-anchor="middle">{v:g}</text>' for v in xticks]
    out += [f'<text x="{left - 7}" y="{y(v) + 5:.1f}" text-anchor="end">{f"{v:g}".replace("-", "−")}</text>'
            for v in yticks]
    out.append(f'<text class="xl" x="{(left + w) / 2:.0f}" y="{h - 5}" text-anchor="middle">{xlabel}</text>')
    out.append(f'<text x="0" y="13">{ylabel}</text>')
    for at, text in marks:
        out.append(f'<path class="event-line" d="M{x(at):.1f} {top}V{h - bottom}"/>'
                   f'<text x="{x(at) + 5:.1f}" y="{top + 15}">{text}</text>')
    out += [f'<text class="t{name}" x="{w - 2 - 18 * k}" y="13" text-anchor="end">{name}</text>'
            for k, name in enumerate("cba")]
    out.append(f'<text x="{w - 58}" y="13" text-anchor="end">Phase</text>')
    for name, values in zip("abc", phases):
        points = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in zip(*thin(t, np.asarray(values), 620)))
        out.append(f'<polyline class="p{name}" points="{points}"/>')
    out += [f'<text class="t{name}" x="{x(at):.1f}" y="{y(v):.1f}" text-anchor="{anchor}">{text}</text>'
            for name, at, v, anchor, text in notes]
    return "".join(out) + "</svg>"


# ---------------------------------------------------------------- reference from the docstrings

REFERENCE = {
    "Circuits": ["qt.Circuit", *(f"qt.Circuit.add_{name}" for name in (
        "resistor", "inductor", "capacitor", "voltage_source", "current_source", "switch", "diode",
        "mutual_inductance", "line", "transformer", "rectifier", "grid_following_inverter", "grid_forming_inverter",
        "battery", "induction_motor", "single_phase_motor", "composite_load", "data_center",
        "synchronous_generator", "model")),
        "qt.CMLD", "qt.CMLDMotor", "qt.DataCenter", "qt.PERC1", "qt.PERC2", "qt.VFD", "qt.Element"],
    "Runs and results": ["qt.simulate", "qt.SimulationResult", "qt.SwitchEvent", "qt.ResistanceEvent",
                         "qt.sine", "qt.step", "qt.constant", "qt.compressor_load", "qt.Model"],
    "Controls": ["qt.control.Now", "qt.control.every", "qt.control.PI"],
    "Exciters, governors and stabilizer": [f"qt.{name}" for name in (
        "SEXS", "EXST1", "ESDC1A", "ESDC2A", "ESAC1A", "TGOV1", "GAST", "HYGOV", "IEEEG1", "IEEEST")],
    "Power flow and grid files": [f"qt.powerflow.{name}" for name in (
        "Case", "newton_power_flow", "ac_power_flow", "dc_power_flow", "PowerFlowResult", "from_ppc", "load_matpower",
        "load_psse_raw", "load_psse_dyr", "Dynamics", "Load", "to_circuit", "write_psse_raw", "grid_case",
        "make_ybus", "make_sbus", "make_bdc", "make_b_xb", "bus_types")],
    "Linear solvers": [*(f"qt.{name}" for name in (
        "LinearSolver", "LUSolver", "HHLSolver", "SignedHHLSolver", "DilationSolver", "QSVTSolver", "VQLSSolver",
        "SchurSolver", "DiagonalScaling", "get_solver")), "qtransient.linsolve.QuantumLinearSolver"],
    "Accuracy and comparison of solvers": [f"qt.{name}" for name in (
        "VoltageTolerance", "VoltageReport", "voltage_gain", "VoltageGain", "compare_histories", "HistoryComparison",
        "benchmark", "BenchmarkReport", "linear_systems", "LinearSystem", "score", "Score")],
    "Readout of one voltage": [f"qtransient.{name}" for name in (
        "probe.voltage_probe", "probe.VoltageProbe", "measurement.prepare_hhl_readout", "measurement.HHLReadout",
        "measurement.SignedEstimate", "measurement.sample_hhl", "measurement.HHLMeasurement", "noise.aer_sampler",
        "hardware.compile_batch", "hardware.RoutedReadout", "hardware.decode_batch")],
    "Refinement with finite shots": [*(f"qt.{name}" for name in (
        "FeedbackSolver", "FixedShots", "IntegralShots", "KalmanShots", "SeekingShots", "PredictiveShots",
        "DeadlineShots", "TimeModel", "refine")), "qtransient.linsolve.feedback.RefineResult",
        "qtransient.linsolve.feedback.budget_with_step_cost", "qt.simulate_refinement", "qt.tomography"],
    "Switched circuits, first-order loop": [
        "qtransient.switching.simulate_switched", "qtransient.switching.switched_voltage_gain",
        "qtransient.switching.SwitchedVoltageGain", "qtransient.switching.synchronous_buck",
        *(f"qt.inverter.{name}" for name in (
            "three_phase_inverter", "sinusoidal_duties", "pwm_events", "cycle_metrics", "CycleMetrics"))],
    "Statistical switching": [*(f"qt.{name}" for name in (
        "closing_angle_peaks", "peak_voltage", "two_percent_value", "exceedance_probability", "qae_probabilities",
        "qae_estimates", "qae_run", "qae_cost", "qae_error_bound")), *(f"qtransient.resources.{name}" for name in (
        "oracle_cost", "state_space", "run_state_space", "fixed_point_peaks"))],
    "Continuous-time solutions": [f"qtransient.validation.{name}" for name in (
        "series_rlc_reference", "line_reference", "EMTReference")],
}


def find(name):
    import importlib

    module, _, rest = name.partition(".")
    if module == "qtransient":
        module, _, rest = name.rpartition(".")
        return getattr(importlib.import_module(module), rest)
    thing = qt
    for part in rest.split("."):
        thing = getattr(thing, part)
    return thing


def signature(name, thing):
    """Name and arguments with their defaults, without the types that the text explains."""
    call = inspect.signature(thing)
    arguments = [p.replace(annotation=inspect.Parameter.empty) for p in call.parameters.values() if p.name != "self"]
    if len(arguments) == 2 and {p.kind.name for p in arguments} == {"VAR_POSITIONAL", "VAR_KEYWORD"}:
        return name
    text = str(call.replace(parameters=arguments, return_annotation=inspect.Signature.empty))
    return name + re.sub(r"<function (\w+) at 0x\w+>", r"\1", text)


def marked(text, anchors):
    """Inline markup of a docstring as HTML. Names and guides that the site has become links."""
    def code(name):
        guide = re.fullmatch(r"docs/(\w+)\.md", name)
        if guide and f"docs/{guide[1]}.md" in PAGES:
            return f'<a href="guides/{guide[1]}.html">{guide[1].replace("_", " ")}</a>'
        short = name.replace("qtransient.", "qt.")
        target = next((a for a in (name, short, f"qt.{short}", f"qt.Circuit.{short}") if a in anchors), None)
        body = f"<code>{esc(name, quote=False)}</code>"
        return f'<a href="#{target}">{body}</a>' if target else body

    out, last = [], 0
    for m in re.finditer(r"``(.+?)``|:\w+:`~?\.?([^`]+)`|(?<![\w`])\*([^*\s][^*\n]*)\*(?!\w)", text, re.S):
        out.append(esc(text[last:m.start()], quote=False))
        out.append(f"<em>{esc(m[3], quote=False)}</em>" if m[3] else code(re.sub(r"\s+", " ", m[1] or m[2])))
        last = m.end()
    return "".join(out) + esc(text[last:], quote=False)


def docstring(text, anchors):
    """Paragraphs, lists of parameters, bullets and listings of a docstring as HTML."""
    text = re.sub(r"^(\S[^\n]*)\n-{3,}\n", r"\n@@\1\n\n", text, flags=re.M)
    out, fields = [], False
    for block in re.split(r"\n\s*\n", text.strip("\n")):
        block = block.strip("\n")
        lines = block.split("\n")
        if block.startswith("@@"):
            title = block[2:]
            fields = title in ("Parameters", "Returns", "Attributes", "Raises", "Yields")
            out.append(f"<h4>{title}</h4>\n")
        elif block.lstrip().startswith(">>>"):
            code = "\n".join(re.sub(r"^\s*(>>>|\.\.\.) ?", "", line) for line in lines)
            out.append(listing(code))
        elif fields and not lines[0].startswith(" ") and (" : " in lines[0] or lines[1:] and lines[1].startswith(" ")):
            out.append("<dl>")
            entry = []
            for line in [*lines, None]:
                if line is not None and (line.startswith(" ") or not line):
                    entry.append(line.strip())
                    continue
                if entry:
                    out.append(f"<dd>{marked(' '.join(entry[1:]), anchors)}</dd>" if entry[1:] else "")
                if line is not None:
                    names, _, kind = line.partition(" : ")
                    kind = f", {marked(kind, anchors)}" if kind else ""
                    out.append(f"<dt><code>{esc(names, quote=False)}</code>{kind}</dt>")
                    entry = [line]
            out.append("</dl>\n")
        elif fields and lines[0].startswith(" "):  # another paragraph on the last parameter
            out.insert(-1, f"<dd>{marked(' '.join(line.strip() for line in lines), anchors)}</dd>")
        elif all(re.match(r"\s*- |\s{2,}", line) for line in lines):
            items = [" ".join(item.split()) for item in re.split(r"(?:^|\n)\s*- ", block) if item.strip()]
            out.append("<ul>" + "".join(f"<li>{marked(item, anchors)}</li>" for item in items) + "</ul>\n")
        else:
            out.append(f"<p>{marked(' '.join(line.strip() for line in lines), anchors)}</p>\n")
    return "".join(out)


class Reference:
    """The page with all functions and classes."""
    title, formulas = "Python API", False

    def __init__(self):
        anchors = {name for names in REFERENCE.values() for name in names}
        out, self.toc = [], []
        self.sections = [["python-api", self.title, ""]]
        for group, names in REFERENCE.items():
            anchor = slug(group, set())
            self.toc.append((2, anchor, group))
            out.append(f'<h2 id="{anchor}"><a href="#{anchor}">{group}</a></h2>\n')
            for name in names:
                thing = find(name)
                text = inspect.getdoc(thing)
                call = esc(signature(name, thing), quote=False)
                out.append(f'<section><h3 id="{name}"><a href="#{name}">{call}</a></h3>\n{docstring(text, anchors)}')
                methods = [m for m, f in vars(thing).items() if not m.startswith("_") and f"{name}.{m}" not in anchors
                           and (inspect.isfunction(f) or isinstance(f, property)) and inspect.getdoc(getattr(thing, m))
                           ] if inspect.isclass(thing) else []
                if methods:
                    out.append("<h4>Methods and properties</h4>\n<dl>")
                    for m in methods:
                        f = vars(thing)[m]
                        label = m if isinstance(f, property) else signature(m, f)
                        first = inspect.getdoc(getattr(thing, m)).split("\n\n")[0].replace("\n", " ")
                        out.append(f"<dt><code>{esc(label, quote=False)}</code></dt><dd>{marked(first, anchors)}</dd>")
                    out.append("</dl>\n")
                out.append("</section>\n")
                self.sections.append([name, name, re.sub(r"``|:\w+:|`~?|-{3,}", "", text)])
        intro = ("<p>Import the package as <code>qt</code>. Quantities are in volts, amperes, watts, ohms, henries, "
                 "farads and seconds, unless a name ends in another unit, such as <code>length_km</code> or "
                 "<code>xd_pu</code>. The text comes from the docstrings, so <code>help(qt.simulate)</code> shows the "
                 "same.</p>\n")
        self.html = f'<h1 id="python-api">{self.title}</h1>\n{intro}<div class="api">{"".join(out)}</div>\n'


# ---------------------------------------------------------------- pages written in HTML

class Written:
    """An article in website/, whose links with repo: name a file of the repository."""

    def __init__(self, name, page, values=()):
        text = (WEBSITE / name).read_text(encoding="utf-8")
        for key, value in dict(values).items():
            text = text.replace("{{" + key + "}}", value)
        links = Text("", "index", page)
        self.html = re.sub(r'href="repo:([^"]+)"', lambda m: links.link(m[1]), text)
        self.html = re.sub(r'<pre><code class="(\w+)">(.*?)</code></pre>\n?',
                           lambda m: listing(html.unescape(m[2]), m[1], m[1] == "text"), self.html, flags=re.S)
        self.html = "".join(part if part.startswith("<pre") else glued(part)
                            for part in re.split(r"(<pre.*?</pre>)", self.html, flags=re.S))
        self.formulas = False
        self.toc = [(int(m[1]), m[2], m[3]) for m in re.finditer(r'<h([23]) id="([^"]+)">(.*?)</h\1>', self.html)]
        self.html = re.sub(r'<h([23]) id="([^"]+)">(.*?)</h\1>', r'<h\1 id="\2"><a href="#\2">\3</a></h\1>', self.html)
        parts = re.split(r'<h[123][^>]* id="([^"]+)">(.*?)</h[123]>', self.html)
        plain = lambda s: html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s))).strip()  # noqa: E731
        self.sections = [[parts[k], plain(parts[k + 1]), plain(parts[k + 2])] for k in range(1, len(parts), 3)]
        self.title = self.sections[0][1]


# ---------------------------------------------------------------- the site

def index(title, intro, groups, page):
    """Page that lists guides or tutorials with one line on each."""
    out = [f'<main id="main" class="index"><h1>{title}</h1>\n{intro}<div class="groups">']
    for group, entries in groups.items():
        out.append(f"<section><h2>{group}</h2><dl>" if group else "<section><dl>")
        for target, (label, line) in entries.items():
            out.append(f'<dt><a href="{between(page, target)}">{label}</a></dt><dd>{line}</dd>')
        out.append("</dl></section>")
    return "\n".join(out) + "</div></main>"


def front_page_charts():
    """Recompute the two runs that the front page shows."""
    import first_simulation as first
    import line_reclosing as reclosing

    run, _, trip = reclosing.simulate()
    opened = max(e.time_s for e in run.events if not e.closed and e.resistor != "fault")
    volts = [run.v(f"far {p}") / reclosing.PEAK for p in "abc"]
    closed = trip + reclosing.DEAD
    top = float(max(np.abs(v[run.t > closed]).max() for v in volts))
    oscillogram = chart(
        "Voltages at the far end of a 230 kV line during a fault, after the breaker opens and after it recloses",
        run.t * 1e3, volts, size=(560, 236), xticks=(0, 20, 40, 60, 80, 100, 120), yticks=(-2, 0, 2),
        xlabel="Time (ms)", ylabel="Voltage (per unit)",
        marks=((reclosing.FAULT_AT * 1e3, "Fault"), (opened * 1e3, "Breaker open"), (closed * 1e3, "Reclosed")))
    run = qt.simulate(first.build_circuit(), first.DT, first.END)
    volts = [run.v(f"{p}{first.SECTIONS}") / first.PEAK for p in "abc"]
    peak = int(np.abs(volts[0]).argmax())
    energization = chart(
        "Voltages at the open end of a 230 kV line after energization", run.t * 1e3, volts, size=(560, 330),
        xticks=(0, 10, 20, 30, 40, 50), yticks=(-2, -1, 0, 1, 2), xlabel="Time (ms)", ylabel="Voltage (per unit)",
        notes=[("a", run.t[peak] * 1e3 + 0.7, volts[0][peak] - 0.02, "start",
                f"{abs(volts[0][peak]):.2f} in phase a")])
    return dict(oscillogram=oscillogram, reclosing_peak=f"{top:.2f}", energization=energization)


def write_pages(out):
    """Write all pages, pictures and the search data. Return the HTML documents by path."""
    documents, search = {}, []

    def add(page, name, body, text, **options):
        documents[page] = shell(page, name, body, formulas=text.formulas, **options)
        search.extend([page + (f"#{anchor}" if k else ""), name, heading if k else "", " ".join(words.split())]
                      for k, (anchor, heading, words) in enumerate(text.sections))

    guides = {place(name): entry for group in GUIDES.values() for name, entry in group.items() if "." not in name}
    order = [("guides/index.html", "Guides"), *((page, label) for page, (label, _) in guides.items())]
    for page, label in order[1:]:
        source = f"docs/{Path(page).stem}.md"
        text = Text((ROOT / source).read_text(encoding="utf-8"), source, page)
        after = (f'<p class="source"><a href="{GITHUB}/blob/main/{source}">Source of this page</a></p>\n'
                 + neighbors(page, order))
        add(page, text.title, article(page, text, after), text, kind="guide", description=guides[page][1])
    documents["guides/index.html"] = shell("guides/index.html", "Guides", index(
        "Guides", f"<p>{len(guides)} guides on the models, their validation and the quantum linear solvers. Each "
        "guide to a network element has an example with its output, a table of the arguments, the equations and a "
        "comparison with an exact solution.</p>",
        {group: {place(name): entry for name, entry in entries.items()} for group, entries in GUIDES.items()},
        "guides/index.html"),
        description="Guides to all models, their validation and the quantum linear solvers")

    order = [("tutorials/index.html", "Tutorials"), *((place(name), label) for name, (label, _) in TUTORIALS.items())]
    for page, label in order[1:]:
        source = f"notebooks/{Path(page).stem}.ipynb"
        body, pictures = notebook(ROOT / source)
        # The site has names of its own for the tutorials, and its own links between them
        body = re.sub(r"\A# [^\n]*\n+\*\*qtransient [^\n]*\n", f"# {label}\n", body)
        text = Text(body, source, page)
        for k, data in enumerate(pictures):
            name = f"{Path(page).stem}-{k}.png"
            (out / "tutorials").mkdir(parents=True, exist_ok=True)
            (out / "tutorials" / name).write_bytes(data)
            width, height = png_size(data)
            picture = (f'<img src="{name}" width="{width}" height="{height}" alt="Output of the cell above" '
                       'loading="lazy">')
            text.html = text.html.replace(f"<p>PICTURE{k}</p>", f'<figure><a href="{name}">{picture}</a></figure>')
        first = (f'<p class="source"><a href="{between(page, "files/" + source)}" download>Download the notebook</a> '
                 "to run it in JupyterLab. This page shows its saved output.</p>\n")
        text.html = text.html.replace("</h1>\n", f"</h1>\n{first}", 1)
        add(page, label, article(page, text, neighbors(page, order)), text, kind="guide",
            description=TUTORIALS[Path(page).stem][1])
    documents["tutorials/index.html"] = shell("tutorials/index.html", "Tutorials", index(
        "Tutorials", "<p>Nine Jupyter notebooks with their saved output. To change the settings yourself, install the "
        f'tutorial tools in a checkout of the <a href="{GITHUB}">repository</a> or in the '
        f'<a href="../files/qtransient-{qt.__version__}.zip" download>source archive</a>, and open the folder in '
        "JupyterLab.</p>" + listing('python -m pip install -e ".[tutorial]"\npython -m jupyterlab notebooks', "sh"),
        {"": {place(name): entry for name, entry in TUTORIALS.items()}}, "tutorials/index.html"),
        description="Nine Jupyter notebooks on transients, power flow and quantum linear solvers")

    for source, name in (("CHANGELOG.md", "Changelog"), ("ROADMAP.md", "Roadmap"), ("CONTRIBUTING.md", "Contributing")):
        text = Text((ROOT / source).read_text(encoding="utf-8"), source, PAGES[source])
        if source == "CHANGELOG.md":  # its versions are headings of the first level
            text.toc = []
            text.html = re.sub(r"<(/?)h1", r"<\1h2", text.html)
            text.html = f'<h1 id="changelog">{name}</h1>\n' + text.html
            text.sections.insert(0, ["changelog", name, ""])
            text.toc = [(2, a, esc(h)) for a, h, _ in text.sections[1:]]
        add(PAGES[source], name, article(PAGES[source], text), text, kind="guide")
    text = Text("# License\n", "LICENSE", "license.html")
    text.html += f"<pre>{esc((ROOT / 'LICENSE').read_text(encoding='utf-8'))}</pre>\n"
    add("license.html", "License", article("license.html", text), text, kind="guide")

    text = Reference()
    add("api.html", text.title, article("api.html", text), text, kind="guide",
        description="All functions and classes of qtransient with their arguments")
    text = Written("validation.html", "validation.html")
    add("validation.html", text.title, article("validation.html", text), text, kind="guide",
        description="Comparisons of qtransient with PSCAD, PSS/E, ngspice, ANDES, PYPOWER and exact solutions")
    text = Written("quantum.html", "quantum.html")
    add("quantum.html", text.title, article("quantum.html", text), text, kind="guide",
        scripts=("data.js", "quantum.js"),
        description="Results of HHL, VQLS and QSVT in simulations of power systems, to explore in the browser")

    example = re.search(r"## First simulation.*?```python\n(.*?)```\n\n```text\n(.*?)```",
                        (ROOT / "README.md").read_text(encoding="utf-8"), re.S)
    text = Written("home.html", "index.html", dict(front_page_charts(), example=listing(example[1]),
                                                   output=listing(example[2], output=True)))
    documents["index.html"] = shell(
        "index.html", "qtransient", text.html, kind="front",
        description="Open-source simulation of electromagnetic transients and power flow in Python, "
                    "with classical and quantum linear solvers")

    for page, document in documents.items():
        path = out / page
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(document, encoding="utf-8", newline="\n")
    (out / "search.js").write_text(f"const SEARCH = {json.dumps(search, ensure_ascii=False)};\n",
                                   encoding="utf-8", newline="\n")
    return documents
