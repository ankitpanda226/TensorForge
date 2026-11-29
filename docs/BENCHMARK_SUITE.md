# Repeated GEMM benchmark suite

## Scope

The first GPU milestone measured a single 256³ GEMM in job 3742. This suite
produced the first repeated baseline in job 3748 (see RUN_3748.md). The next
experiment adds a register-tiled64 FP32 kernel alongside naive, tiled16, tiled32
and cuBLAS. No speedup for the new kernel or Tensor Core support is claimed.

Default shapes (M,N,K):

- Square: 64³, 128³, 256³, 512³, 1024³.
- Ragged: 127×129×33, 257×255×65.
- Tall: 1024×64×256.
- Wide: 64×1024×256.
- Long reduction: 64×64×1024.

Five separate executable trials per shape produce 50 processes and 250 kernel
samples. Each trial uses a recorded input seed, rotates the five-kernel order
and averages 50 CUDA-event iterations following three warmup calls per kernel.
Shapes/trials are shuffled with a fixed seed; the exact task order is saved.
CPU double-accumulation correctness checks precede timing every implementation.
Allocations, transfers and reference computation are excluded from event timing.

## Artifacts and failure behavior

The existing COOK job runs CTest and a single-shape smoke benchmark first, then:

```bash
srun --ntasks=1 python3 scripts/benchmark_suite.py --executable ./build-gpu/tensorforge   --output "$RUN/sweep" --trials 5 --iterations 50
```

- sweep/manifest.json: executable hash, exact plan/order/seeds, start/end UTC,
  completion status and completed-trial count.
- sweep/trials.csv: every kernel sample with trial/seed/order/iterations.
- sweep/summary.csv: per-shape/kernel trial count, median, min/max, interquartile
  spread, median-derived throughput and comparisons with naive/cuBLAS.
- sweep/raw/: individual stdout CSV, stderr/device metadata and process status.
- sweep-progress.txt: progress log saved by the Slurm batch script.

No trials are dropped or automatically retried. Invalid/missing/duplicate kernel
rows, wrong shapes, nonfinite numbers, inconsistent throughput, process failure
or timeout fail the suite. Raw output and partial trials are preserved. A summary
is written only after all tasks succeed; existing output directories cannot be
overwritten. A killed job may retain a running manifest rather than a completed
one, which must not be treated as success.

CLI controls are also available for targeted runs:

```bash
./build-gpu/tensorforge 257 255 65 --seed 1001 --iterations 50 --order 3
```

Order is 1–5, seed 1–1000000 and iterations 1–10000. Default invocation and
three-dimensional invocations remain compatible with the original smoke job.

## Execution and interpretation

From the local TensorForge directory, submit with `bash scripts/cook.sh submit t4`.
The job requests one GPU, four CPUs, 8 GiB RAM and 15 minutes, and excludes
cook033/cook034 following their device-query failures. The suite's 1024³ CPU
oracle is intentionally expensive; elapsed time is not established until run.

The new run uses a T4, so do not attribute differences versus the original GTX
1080 Ti run to code changes. Compare implementations within the same suite.
Five separate process trials improve visibility into variability but are not
proof of statistical independence, device isolation or confidence intervals.
They do not establish cached autotuning or broad superiority over cuBLAS.

Local CTest verifies CLI parsing, aggregation, rotated/renamed mock workflow,
and preservation of failed trials. Mock-executable test data only live in
temporary test directories, and never become measured performance artifacts.
The four-kernel version compiled, passed eight CTest checks and completed all
50 trials in job 3748. The new five-kernel version (including register64) compiled and passed all eight
CTest checks in job 3749, with all 50 trials / 250 samples complete. See
RUN_3749.md for the results. The five trial rotations cover every possible cyclic
starting position once per shape.
