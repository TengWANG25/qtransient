# Reviewing the 1.0 candidate

The six development branches through 0.9 were merged in order into [main at 646d24e](https://github.com/TengWANG25/qtransient/commit/646d24ecaba97dfa3e7f45fd12e04463befd13e8). Their final tree matches the tested 0.9 preview. The 1.0.0rc2 candidate and the additions in [#8](https://github.com/TengWANG25/qtransient/pull/8) followed in [main at de763b3](https://github.com/TengWANG25/qtransient/commit/de763b3abfa82331dd1aba9c3f2357fce4ce08a2). The published tag remains `v0.3.0`.

## Review checklist

- Compare the [public API](api_compatibility.md) with earlier applications. In a clean environment, build both distributions and run the tests against the installed wheel. The extended CI job checks the original [0.3.0 tests](https://github.com/TengWANG25/qtransient/tree/v0.3.0/tests) and the candidate contract.
- Run the [replication protocol](replication.md) with `--require-ngspice`, execute the notebooks, check the offline downloads and compare against the [archived data](../benchmarks). Keep failed or skipped cases visible.
- Rehearse the [two-polarity experiment](hardware.md#rehearse-a-physical-trial-locally) and replay it in a fresh process. The rehearsal only validates local operation. Record any physical trial separately, with explicit approval and a resource budget.
- Review unresolved defects and [external replication reports](../CONTRIBUTING.md#reproduce-a-study). Report independent research use only when supported by evidence.

The manual publishing workflow is pinned to the historical 0.3.0 tag. Review the workflow, environment and release metadata separately before publishing any later tag. Do not move the existing tag.

## Original 0.3.0 release procedure

GitHub hosts the reviewed source. Zenodo archives the GitHub release and assigns a DOI. PyPI distributes the wheel and source distribution. These are separate actions. Neither a push nor a GitHub release starts the PyPI upload.

## One-time setup

1. **GitHub.** Use the public repository `TengWANG25/qtransient`. If it already exists, preserve its history and review changes against its default branch. If it is new, create an empty repository before pushing the reviewed sources. Confirm the [MIT license](../LICENSE), authors, package URLs and [citation metadata](../CITATION.cff). Check that the repository contains no credentials, private data, notebook secrets or local paths.
2. **Release protection.** Under **Settings → Environments**, create `pypi`. Select **Selected branches and tags**, add a **Tag** rule for `v0.3.0` and leave branches unlisted. Designate a required reviewer. Prevent self-review when another reviewer is available. Protect the default branch and restrict modifications to release tags. The workflow names an environment, but its [protection rules](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) must be configured in the repository.
3. **Zenodo.** Link the GitHub account authorized for this public repository. In the Zenodo profile menu choose **GitHub**, find the repository and [enable it](https://help.zenodo.org/docs/vcs/enable-repository/) **before publishing the GitHub release**. Zenodo reads [CITATION.cff](https://help.zenodo.org/docs/vcs/describe-software/citation-file/) unless a `.zenodo.json` file overrides it.
4. **PyPI.** Check the project name and account ownership. For a new project, sign in to PyPI and open **Account settings → Publishing**. Add a [pending GitHub publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) with the values below. A pending publisher does not reserve the name. If the project already belongs to you, use [the project's Publishing settings](https://docs.pypi.org/trusted-publishers/adding-a-publisher/). If someone else owns it, stop and resolve the package name before tagging.

| PyPI field | Value |
| --- | --- |
| Project name | `qtransient` |
| Owner | `TengWANG25` |
| Repository | `qtransient` |
| Workflow filename | `publish.yml` |
| Environment | `pypi` |

Only the final job has `id-token: write`. [Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/) exchanges the GitHub identity for short-lived authorization. No PyPI token or password belongs in repository files or GitHub secrets.

## Verify and tag the release

Start with a clean checkout. Compare `pyproject.toml`, `src/qtransient/__init__.py` and `CITATION.cff` against 0.3.0. Review the [changelog](../CHANGELOG.md), examples and benchmark data.

```bash
python -m pip install -e ".[dev]" build twine
python -m pytest -q
python examples/emt_accuracy.py --no-plot --check-circuits --out benchmark-run
python -m build
python -m twine check --strict dist/*
```

Review test and benchmark output. Confirm the default branch includes `.github/workflows/publish.yml`. GitHub requires this for [manual dispatch](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow). Record the reviewed commit SHA and check for an existing tag, GitHub release, Zenodo record and PyPI files before proceeding.

If `v0.3.0` already exists, compare its commit with the reviewed SHA. Never move or recreate a published tag. For a new tag, run the following from the reviewed commit after verifying that `origin` points to the correct repository.

```bash
git tag -a v0.3.0 -m "qtransient 0.3.0"
git push origin refs/tags/v0.3.0
```

## Check the tagged build

With GitHub CLI authenticated to the correct account, [select the tag explicitly](https://cli.github.com/manual/gh_workflow_run). This check skips PyPI.

```bash
gh workflow run publish.yml -R TengWANG25/qtransient --ref v0.3.0 -f publish=false
```

Verify the run's commit SHA, tests and benchmark. The build checks the archive names and embedded metadata, installs the wheel, reruns the tests and lists SHA-256 hashes in the job summary. Check the two files in the `distributions` artifact.

## Publish and confirm

1. **GitHub and Zenodo.** [Draft a GitHub release](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository) against the existing tag. Include the verified changes, benchmark conditions and ideal-readout limitations. Publish once. [Follow the archive status](https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/) in Zenodo. Open the DOI and check the archive, title, authors, license and version. Use the [version DOI](https://zenodo.org/help/versioning) for studies using 0.3.0. Reserve the concept DOI for citations covering all releases. Add the verified DOI to documentation on the default branch without moving the tag.
2. **PyPI.** Dispatch the live run only after the reviewer and publisher are configured. It creates a fresh build of the same tag. Inspect this run's SHA, file hashes and tests before approving the `pypi` job. This job uploads both files to the production index.

```bash
gh workflow run publish.yml -R TengWANG25/qtransient --ref v0.3.0 -f publish=true
```

Check the PyPI project owner, release metadata and both file hashes against the **live** build summary. In a fresh environment away from the source tree, check installation.

```bash
python -m pip install --no-cache-dir qtransient==0.3.0
python -m pip check
python -c "import qtransient as qt; print(qt.__version__)"
```

## Recovery and later releases

- For a failed Zenodo import, inspect the failed release in Zenodo and check the metadata before retrying. Avoid a second independent upload of the same release.
- For a failed PyPI run, inspect which files actually arrived. Retry after correcting configuration if no files were published. For a partial upload, verify the existing hash and recover the missing file from that same build before deciding how to proceed. [PyPI does not allow filename reuse](https://docs.pypi.org/publishing/troubleshooting/).
- For a new release, update the package, citation, changelog, documentation, workflow identity and exact filename checks together. Update the environment's allowed tag and repeat verification on the new commit. Keep earlier versions intact. A successful first PyPI publication converts the pending publisher into a regular publisher.
