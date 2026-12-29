# Documentation website

![Upper part of the front page, a one-line diagram and the voltages of a reclosing line](preview.png)

[tools/build_docs.py](../tools/build_docs.py) builds the [website](https://tengwang25.github.io/qtransient/) from the guides, the tutorials, the docstrings of the package and the files in this folder. Run these commands at the root of the source checkout, with Python 3.10 or later:

```sh
python -m pip install -e ".[quantum,docs]"
python tools/build_docs.py
```

Then open `site-output/index.html` in a browser. The pages need no server and no network. `--out PATH` chooses another folder. Start with an empty one, so that no page of an older build stays in it.

## Sources of the pages

| Page | Source |
| --- | --- |
| Front page | `home.html`, with the code of the [README](../README.md#first-simulation). The builder runs the [first simulation](../examples/first_simulation.py) and the [reclosing line](../examples/line_reclosing.py) and draws their voltages |
| Guides | `docs/*.md` |
| Tutorials | `notebooks/*.ipynb` with their saved output |
| API | The docstrings of the package |
| Validation | `validation.html` |
| Quantum solvers | `quantum.html` and `quantum.js`, with the [recorded results](#recorded-results) of the studies |
| Changelog, roadmap, contributing and license | The files at the root of the repository |

`page.html` is the frame around every page. [tools/pages.py](../tools/pages.py) turns the texts into HTML. It also has the order of the guides and tutorials, their names in the navigation and the list of functions on the API page.

To add a guide, write `docs/name.md` and enter it in `GUIDES` there. To add a function to the API page, enter it in `REFERENCE`. The tests fail if a guide or a public function is missing.

In `home.html`, `validation.html` and `quantum.html` a link such as `repo:docs/line.md#checks` names a file of the repository. The builder makes it a link to the page of that guide, or to the file on GitHub. The folder `files/` of the site holds copies of these files and the source archive. Pages that are opened from a folder use the copies.

## Formulas

[KaTeX](https://katex.org) sets the formulas in the browser. GitHub shows the same guides, but its Markdown first removes a backslash in front of a punctuation mark. Within a formula write `\thinspace` for `\,`, `\Vert` for `\|`, and `\cr` for a `\\` that is not at the end of a line. The [tests](../tests/test_website.py) reject the other forms and set every formula with KaTeX if Node.js is installed.

## Recorded results

The builder stops if a link, a heading or a file is missing. It also checks the data of the Quantum solvers page:

- All 36 runs of the [accuracy benchmark](../benchmarks/emt_accuracy.csv) are there. The voltages of the line with sparse LU and with 5 to 8 clock qubits are computed again, and their peaks and errors must agree.
- The 24 adaptive runs of the [scaling study](../benchmarks/scaling.csv) are complete.
- The [fault](../benchmarks/fault_clearing.csv) runs again at steps of 20, 10 and 5 µs and must differ from ngspice as much as [recorded](../benchmarks/spice.csv).
- The two [inverter](../benchmarks/inverter.csv) runs of 40 ms are repeated. The balanced one is compared with a closed-form solution.
- The [readout estimates](../benchmarks/readout.csv) and the counts with [device noise](../benchmarks/hardware.csv) are decoded again, with their 95 % intervals.
- The [72 power flows](../benchmarks/large_networks.csv) are complete and meet the mismatch that they claim, and so do the [26 comparisons with PYPOWER](../benchmarks/mesh_validation.csv).

No simulation runs in the browser.

## Style

The site looks like an engineering drawing. It has black lines on white paper and three colors, those of the phases a, b and c in the figures. Links have the color of phase a.

| Font | Use | License |
| --- | --- | --- |
| [Routed Gothic](https://webonastick.com/routed-gothic/) | Titles, navigation and labels, in the letters of the Leroy templates that drafters used | [OFL](fonts/OFL-routed-gothic.txt) |
| [STIX Two Text](https://www.stixfonts.org) | Text | [OFL](fonts/OFL-stix-two-text.txt) |
| [Fira Mono](https://github.com/mozilla/Fira) | Code | [OFL](fonts/OFL-fira-mono.txt) |

The fonts and KaTeX ([MIT license](katex/LICENSE)) are in this folder, so the pages load nothing from other servers. `preview.png` is the picture that messengers and social networks show with a link to the site. It is a screenshot of the front page with 1200 by 630 pixels.

## Publish the site

In the GitHub repository, open **Settings → Pages** and select **GitHub Actions** as the build source. On the default branch, choose **Actions → Publish documentation → Run workflow**. Then open the site and try some links. Repeat this after every change of the documentation. The workflow does not depend on the [release of a version](../docs/maintainers.md).

See [GitHub's instructions for custom workflows](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).
