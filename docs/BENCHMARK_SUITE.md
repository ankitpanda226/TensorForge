# Repeated GEMM and selection benchmark suite

## Current experiment

The next batch job evaluates shape-v1 custom-kernel dispatch. It runs a training
profile with the original ten shapes and a disjoint held-out profile with ten
new shapes. The policy was fixed from job 3749 before held-out measurement.
See SHAPE_SELECTION.md for the exact rule, shape split and interpretation.

Each profile runs six separate executable trials per shape: 60 processes, 360
kernel rows and 60 summaries. Combined: 120 trials / 720 rows. The six variants
are naive, tiled16, tiled32, register64, cuBLAS and auto. Every auto row includes
its actual implementation. All six cyclic kernel starting positions are used
once per shape, and the task order is shuffled with a saved seed.

Every row validates against a CPU double-accumulation reference before timing.
Timing averages 50 CUDA-event iterations after three warmups per kernel. Buffer
allocation, transfers, CPU reference, CPU policy choice and handle setup are
outside timing. These are kernel timing comparisons, not end-to-end latency.

## Artifacts

After CTest and the single-shape benchmark, the batch file runs:

```bash
srun --ntasks=1 python3 scripts/benchmark_suite.py --executable ./build-gpu/tensorforge   --output "$RUN/selection-train" --shape-set train --trials 6 --iterations 50
srun --ntasks=1 python3 scripts/benchmark_suite.py --executable ./build-gpu/tensorforge   --output "$RUN/selection-heldout" --shape-set heldout --trials 6 --iterations 50
```

Each output directory contains:

- manifest.json: executable hash, profile, exact task order/seeds, status and
  completed-trial count.
- trials.csv: raw kernel rows with trial, seed, iterations, order and implementation.
- summary.csv: trial count, median, min/max, interquartile spread, throughput,
  comparisons to naive/cuBLAS and regret_vs_best_custom.
- raw/: per-process stdout CSV, stderr/device metadata and process status.

Corresponding selection-train-progress.txt / selection-heldout-progress.txt
logs are retained in the job result directory. Inspect manifest status and
job/test exit status before interpreting any CSV.

## Failure behavior

Trials are never discarded or automatically retried. Missing/duplicate kernel
rows, invalid implementation labels, wrong shapes, nonfinite values,
inconsistent throughput, changed implementation across trials, failed processes
or timeouts fail the suite. Raw logs and partial trials remain available; a
summary is produced only after full success. Existing result directories cannot
be overwritten. A killed job may retain a running manifest rather than complete.

## Local checks and historical runs

CTest covers CLI/policy parsing, summary arithmetic and selection-regret
calculation, failure preservation, corrupt-output rejection, held-out disjointness
and source snapshot workflows. Synthetic test data stays in temporary folders.

Job 3748 validated the original four-kernel suite (50 trials / 200 rows), and
job 3749 validated register64 (50 trials / 250 rows). Their original snapshots
and artifact schemas remain preserved, with reports RUN_3748.md / RUN_3749.md.
The current six-variant schema adds an implementation column. Do not parse old
raw CSV with the current schema without an explicit conversion.

The next allocation uses one T4, four CPUs, 8 GiB RAM and 15 minutes, excluding
cook033/cook034 after device-query failures. CPU-reference execution for large
shapes is intentionally retained; runtime of this expanded job is unmeasured.
Six process trials improve visibility into spread but do not establish
statistical independence, device isolation or confidence intervals.

## Validated current experiment

Job 3750 compiled and passed all nine CTest checks. Both profiles completed
60 trials / 360 samples each, and all summaries were recomputed successfully.
See RUN_3750.md for training/held-out selection quality and timing variability.
The frozen held-out split is now consumed evaluation data; do not reuse it as an
unseen test set after changing the rule.
