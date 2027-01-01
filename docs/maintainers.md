# Release process

Users install qtransient from [PyPI](https://pypi.org/project/qtransient/). GitHub holds the source code, the tag and the release notes. Every upload to PyPI is started by hand. A push, a tag or a GitHub release alone uploads nothing.

## One-time setup

1. **PyPI account.** [Register on PyPI](https://pypi.org/account/register/) and turn on two-factor authentication, which PyPI [requires of every user](https://blog.pypi.org/posts/2024-01-01-2fa-enforced/).
2. **Publisher.** Open **Publishing** in the sidebar of the account and add a GitHub publisher with the values below. PyPI then accepts uploads from this workflow without a password or a token. It [does not reserve the name](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) `qtransient`. Only the first upload does, so make that upload soon afterwards.

   | Field on PyPI | Value |
   | --- | --- |
   | PyPI project name | `qtransient` |
   | Owner | `TengWANG25` |
   | Repository name | `qtransient` |
   | Workflow name | `publish.yml` |
   | Environment name | `pypi` |

3. **Approval on GitHub (recommended).** In the repository open **Settings → Environments** and create `pypi`. Add yourself as a required reviewer, so that every upload waits for your approval. A single maintainer has to leave **Prevent self-review** off. Allow only tags that match `v*`. A rule for a single tag, such as `v0.3.0`, refuses every other version. Without this step GitHub [creates the environment without any protection](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) at the first upload.
4. **DOI (optional).** [Enable the repository in Zenodo](https://help.zenodo.org/docs/vcs/enable-repository/) before you publish a GitHub release. Zenodo then archives every release and gives it a DOI. It reads the authors and the title from [CITATION.cff](../CITATION.cff).

## Each release

The commands use version 1.0.0rc14 as the example.

1. **Prepare a pull request.** Set the version in `pyproject.toml`, `src/qtransient/__init__.py` and `CITATION.cff`, and make it the first heading of the [changelog](../CHANGELOG.md), followed by the date. This command says which of them differs:

   ```bash
   python tools/check_release.py --tag v1.0.0rc14
   ```

2. **Rehearse the upload.** Run the workflow on the branch with `publish` off. It builds the wheel and the source archive, installs each of them alone, runs the test suite on the wheel and uploads nothing.

   ```bash
   gh workflow run publish.yml -R TengWANG25/qtransient --ref my-branch -f publish=false
   ```

3. **Merge and tag.** Merge the pull request when all checks have passed. Then tag the merge commit.

   ```bash
   git switch main
   git pull
   git tag -a v1.0.0rc14 -m "qtransient 1.0.0rc14"
   git push origin v1.0.0rc14
   ```

4. **Upload.** Run the workflow on the tag with `publish` on. It repeats every check and stops if the tag does not match the version. If the environment has a reviewer, approve the job `publish` after the job `build` has passed.

   ```bash
   gh workflow run publish.yml -R TengWANG25/qtransient --ref v1.0.0rc14 -f publish=true
   ```

5. **Check the result.** The summary of the run lists the SHA-256 hashes of both files. Compare them with the hashes on PyPI. Then install the version in a new environment, away from the source code.

   ```bash
   python -m pip install --no-cache-dir qtransient==1.0.0rc14
   python -c "import qtransient as qt; print(qt.__version__)"
   ```

6. **Publish the release notes.** [Create a GitHub release](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository) for the tag with the entry of the changelog. Mark a candidate as a pre-release.
7. **Update the documentation.** Run **Publish documentation** on `main`, so that the site names the new version.

## If something goes wrong

- **The upload failed.** Look at PyPI for files of this version. If there are none, correct the cause and run step 4 again. If one file is there, raise the version and start again.
- **The release has a defect.** Raise the version. PyPI [never accepts a file name twice](https://docs.pypi.org/publishing/troubleshooting/), even after the file was deleted. [Yank](https://docs.pypi.org/project-management/yanking/) the defective version, so that pip no longer picks it by itself.
- Never move or reuse a tag that was published.

## Before the final 1.0

- Compare the [public interface](api_compatibility.md) with earlier applications. The checks on GitHub run the original [0.3.0 tests](https://github.com/TengWANG25/qtransient/tree/v0.3.0/tests) on the installed wheel.
- Run the [replication protocol](replication.md) with `--require-ngspice`, run the notebooks and compare the results with the [archived data](../benchmarks). Report failed and skipped cases.
- Rehearse the [two-polarity experiment](hardware.md#rehearse-a-physical-trial-locally) and replay it in a new process. Record a trial on a physical device separately, with an approval and a budget.
- Resolve the open defects and collect [results from other researchers](../CONTRIBUTING.md#reproduce-a-study). Say that others use the package only with evidence.
