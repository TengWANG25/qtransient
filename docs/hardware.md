# Can five qubits recover a signed voltage?

The sign survived all 12 local simulations of the two-node RC ramp.
The estimated magnitude fell short in every run. Each individual 95%
interval contained the corresponding noise-model mean and excluded the
ideal circuit mean. See the [raw counts and routes](../benchmarks/hardware.csv)
and [tutorial 9](../notebooks/09_hardware.ipynb).

**All archived runs used local simulation.** The snapshots describe
historical device properties. See the limitations in the
[IBM fake provider guide](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/fake-provider).
These data establish neither present device accuracy nor a quantum speedup.

## Reproduce the study

Use Python 3.12 in the source directory. The optional `hardware` extra
requires Python 3.11 or later. No account is needed for this study.

```bash
python -m pip install -e ".[test,hardware]"
python examples/hardware_study.py --out benchmark-run
python -m pytest -q tests/test_hardware.py tests/test_rehearsal.py tests/test_hardware_assessment.py
```

The [driver](../examples/hardware_study.py) used Python 3.12.10, Qiskit
2.6.3, Aer 0.18.4 and IBM Runtime 0.53.0 on Windows. For each snapshot it
routes the two polarities separately at optimization level 2 with compiler
seeds 17, 42 and 97. Each pair goes to a local `BackendSamplerV2` with
8,192 shots per circuit. The CSV lists the six sample seeds. Compiler
seeds can produce repeated routes on the same calibration. Versions,
platforms and routing can change results.

## Interpret one row

For +1 A, Lima and compiler seed 42, the decoder used 6,344 zeros and
1,848 ones. The scale is 1 V, so the estimate is (6344 − 1848) / 8192 V.
Its individual 95% interval is [0.530411, 0.566854] V.

| Quantity at node b after 100 µs | Voltage | Change from preceding row |
| --- | ---: | ---: |
| Continuous RC solution | 0.747669 V | |
| One trapezoidal step, sparse LU | 0.666667 V | −81.002 mV |
| Ideal routed circuit | 0.666667 V | <0.001 mV |
| Lima noise model, expected value | 0.540478 V | −126.188 mV |
| Finite sample | 0.548828 V | +8.350 mV |

The [ngspice comparison](readout_spice.md) uses the same physical ramp.
Shortening the time step changes the linear system and finite-clock
error. This five-qubit experiment deliberately uses one step with both
eigenvalues on the phase grid. Each run measures a single voltage. No
sampled voltage feeds the next transient step.

The driver checks the routed ideal expectation using a statevector.
It constructs `NoiseModel.from_backend` from each snapshot and uses the
same model for sampling and a density-matrix prediction. The prediction
propagates gate noise up to measurement and applies the measured physical
qubit's assignment matrix once. Aer samples the measured circuit directly.
The results retain every shot without post-selection or mitigation.

| Snapshot | Absolute shift of model mean from ideal | Two-qubit gates | Depth |
| --- | ---: | ---: | ---: |
| Lima, 15 March 2021 | 92.2 to 187.4 mV | 14–17 | 36–50 |
| Manila, 27 May 2024 | 96.8 to 115.4 mV | 13–14 | 38–41 |

The [decoder](readout.md) transforms exact binomial intervals for the
zero probability to volts. Each interval assumes independent identical
shots on one fixed circuit. It excludes uncertainty in device properties,
time discretization, correlations and drift. The driver checks samples
against the model with a two-sided Hoeffding bound at a per-row tail
probability of 1e-9. Coverage of a 95% interval is a reported outcome.

## Rehearse a physical trial locally

Use the same environment as the study. Run the first command once in a
**new** directory. The second command also works after restarting
Python. Both run offline, without an IBM account, physical processor
or billed execution.

```bash
python examples/rehearse_hardware.py --out benchmark-run/rehearsal
python examples/rehearse_hardware.py --out benchmark-run/rehearsal --replay
```

The [rehearsal](../examples/rehearse_hardware.py) uses Runtime
`SamplerV2` in [IBM local testing mode](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/local-testing-mode)
on `FakeManilaV2`. The target is fixed in the code. The default is
4,096 shots per polarity with compiler and simulator seeds of 42.
An optional `--shots` changes the per-circuit count for a new run.
This tests the proposed pilot budget and file handling. The earlier
12-run benchmark uses a different sampler, seeds and shot count.

| Input | Depth | Two-qubit gates | Zeros | Ones | Estimate, V | Individual 95% interval, V |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +1 A | 38 | 13 | 3,225 | 871 | +0.574707 | [+0.548996, +0.599596] |
| −1 A | 41 | 14 | 929 | 3,167 | −0.546387 | [−0.571883, −0.520109] |

These example values came from the 27 May 2024 Manila snapshot in
Runtime 0.53.0 with Qiskit 2.6.3, Aer 0.18.4 and Python 3.12.10 on
Windows. Both five-qubit circuits measured physical index 1 of the
simulated target. Reversing the input changed the observed sign.
Different software versions and layouts can produce different values.

The local run uses the same QPY archive, circuit markers, submission
lock, receipt checks and voltage decoder as the physical pilot. Inspect
`plan.json` and compare each route with its row in `results.json`. The
rehearsal also stores the one-bit outcomes in `samples.json`. Replay
validates the job ID, backend, run markers and shot counts, then recovers
the estimates from those bits. It checks an existing result file or
recreates a missing one without resampling. Local job IDs have no use
on IBM Workloads. The local and physical scripts reject one another's
run files.

## Inspect a plan or saved results offline

Run the [assessment](../examples/assess_hardware.py) on your own trusted
run directory. It prints JSON without changing the files, requesting
credentials, contacting a service or submitting a job.

```bash
python examples/assess_hardware.py benchmark-run/rehearsal --shot-limit 8192
```

The optional limit compares **both circuits combined** with a shot count
you supply. An omitted limit gives `within_shot_limit: null`. Exit status
1 means the planned total exceeds the limit. Invalid files or arguments
give status 2. Status 0 means the file checks for the reported stage
succeeded and any supplied shot limit was met. Always check the stage.
No exit status establishes approval, device access or cost.

| Stage | What the files establish |
| --- | --- |
| `plan_only` | The two routes agree with the saved circuit archive. No receipt or submission lock was found. |
| `lock_without_receipt` | A lock exists. Whether a job started is unknown. For a provider run, check the provider's records before considering another submission. |
| `receipt_without_results` | The receipt matches the plan and lock. No measurements were found. |
| `samples_replayed` | Local bit strings decoded successfully. The tool leaves the missing result file untouched. |
| `results_checked` | Both count totals, estimates and individual 95% intervals agree with the decoder. Local results also agree with the saved bits. |

For the rehearsal above, the two signed errors (estimate minus the discrete
target of ±2/3 V) are −91.96 mV and +120.28 mV. Each interval lies entirely
on the expected side of zero. Neither contains its target. The report
retains unexpected signs and missed targets as experimental outcomes.

The same command can inspect a future `qpu-runs/pilot` directory after
preparation or retrieval. It checks the archive digest, run markers,
polarity order, measured qubits, depths and two-qubit gate counts.
The local rehearsal is labeled `local_rehearsal`. Provider-format files
are labeled `provider_files_unverified` and contain aggregate counts
after retrieval. The CLI always reports `physical_execution_verified`
as false. Verify the authorized account, physical backend, allowed time
and cost, execution history and calibration records separately. The
summary omits job IDs and run tags.

## A future physical run

The separate [job script](../examples/hardware_job.py) uses a previously
configured IBM Quantum account. The workflow was tested with a local
Runtime sampler and simulated service. Authentication, scheduling,
billing and retrieval from a real device remain unverified. See IBM's
[Sampler guide](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/get-started-with-sampler)
and [job retrieval guide](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/save-jobs).

1. Choose an authorized physical backend and a new private directory.
   Replace `BACKEND_NAME` with the same name in both commands below.
   Preparation retrieves metadata and saves two compiled circuits as QPY.
   Review `plan.json` for the target, timestamp, measured qubits,
   depth, gate counts and shots. Use only QPY and receipts you created.

```bash
python examples/hardware_job.py prepare qpu-runs/pilot --backend BACKEND_NAME --shots 4096
```

2. Check your account's allocated time, pricing and permissions separately.
   The example requests 8,192 total shots. The pilot allows at most 8,192
   shots per circuit. A shot limit does not cap cost or execution time.
   **Only this command submits a job. It may incur charges.**

```bash
python examples/hardware_job.py submit qpu-runs/pilot --backend BACKEND_NAME --confirm-total-shots 8192
```

3. Retrieve the existing job. The decoder checks the plan, archive digest,
   backend, job ID, run marker, polarity order and both count totals.
   Review `results.json` alongside the provider's execution and calibration
   records. The recorded properties can change between preparation and
   execution.

```bash
python examples/hardware_job.py fetch qpu-runs/pilot
```

Keep the private directory outside version control. A submission lock
prevents an automatic retry after a connection failure. If a lock exists
without a receipt, inspect IBM Workloads first. After verifying the job
identity, restore `receipt.json` with a `job_id` string and the unchanged
contents of `plan.json` as its `plan` object. Never retry blindly.
Keep account secrets out of source, command arguments and run files.

### What to record for an independent replication

Before collecting data, agree on the backend, number of repetitions,
time windows, circuit order and usage budget. Treat the first pair of
circuits as a pilot. The positive and negative circuits may route
differently. Report both, including unexpected signs and failed jobs.

For each completed pair, retain the unmodified counts, execution time,
actual calibration information if available, layout and two-qubit gate
counts. Record the software versions and any mitigation settings.
Compare each voltage with the corresponding discrete target of ±2/3 V.
Report changes across repetitions separately from the individual
binomial intervals. A repeated run on a different day can probe drift.
Remove private account and job identifiers before sharing data.
