# Build the documentation

Run these commands at the root of the qtransient source checkout, using Python 3.10 or later in a virtual environment.

```sh
python -m pip install -e ".[quantum]"
python tools/build_docs.py
```

Open `site-output/index.html` directly, or run `python -m http.server 8000 --bind 127.0.0.1 --directory site-output` and visit [the local preview](http://127.0.0.1:8000/). Use `--out PATH` on the build command to write to another dedicated directory. Starting with an empty output directory avoids serving stale files.

The builder writes the version of the package into the home page wherever the source has `{{version}}`. The offline site keeps guides in `files/docs/`, tutorials in `files/notebooks/` and their supporting files at the same relative paths as in the source tree. Extract the whole documentation ZIP before following local links. The builder checks the homepage and the inline file links in the guides and notebook Markdown cells against the current build.

The home page opens with the [first simulation](../examples/first_simulation.py). The builder runs it again and draws every fifth sample. The peaks use all samples. The section on closed-loop control shows the saved figure of [its script](../examples/closed_loop_converter.py). A test keeps the code on the page the same as in the README.

The generator checks all 36 configurations in [the CSV](../benchmarks/emt_accuracy.csv), recomputes five line traces and verifies peaks and maximum errors. The chart shows the first 251 samples. The metrics cover all 1,001 samples from 0 through 20 ms. The two controls in the benchmark explorer select existing results. The fault explorer regenerates load voltages at 20, 10 and 5 µs steps during the build, checks them against the [ngspice results](../benchmarks/spice.csv) and displays either voltage or the absolute error relative to the continuous solution. No simulations run in a visitor's browser.

The builder also checks 24 adaptive scaling rows from the [paired study](../benchmarks/scaling.csv). The build includes the source ZIP, nine notebooks, data, derivation, license, citation, contribution guide and roadmap. Review the file list in [the builder](../tools/build_docs.py) when adding source directories or downloads. Test the extracted ZIP in a clean environment before a release.

The inverter explorer uses two 40 ms sparse LU calculations. The build checks the balanced result against a closed-form delta solution, verifies the last-cycle RMS against the solver study and checks that changing the AB resistance leaves line C unchanged in the specified symmetric bridge. The browser displays the final 20 ms in each case.

The signed readout explorer loads 36 rows from the [readout study](../benchmarks/readout.csv). The builder checks count decoding, analytic predictions and interval endpoints without requiring Aer. The gate-noise predictions are precomputed by the optional study driver.

The large-network explorer uses the [72 saved power flows](../benchmarks/large_networks.csv). The builder checks the case and solver combinations, the original mismatch threshold and the partition sizes. Timing values describe local simulations. Reproducing them requires the test extra and the [study driver](../examples/large_networks.py).

The [simulated hardware explorer](../docs/hardware.md) decodes 12 count pairs, checks individual 95% intervals and verifies the one-step target against the [RC benchmark](../benchmarks/readout_spice.csv). Model means come from the archived local Aer runs. The builder also checks all 26 [independent power-flow comparisons](../benchmarks/mesh_validation.csv). Building the site requires the `quantum` extra, because the builder prepares readout circuits. Tutorial 9 reads data and an example script from the unpacked source ZIP.

The replication section links to the [protocol](../docs/replication.md) and [compatibility guide](../docs/api_compatibility.md). The source ZIP includes the drivers. Reports and individual job files stay outside the documentation build.

## GitHub Pages

In the GitHub repository, open **Settings → Pages** and select **GitHub Actions** as the build source. On the default branch, choose **Actions → Publish documentation → Run workflow**. Inspect the deployment URL and test the downloads. Repeat after a documentation change. This manual workflow deploys the site independently of the [software release](../docs/maintainers.md).

See [GitHub's custom workflow instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).
