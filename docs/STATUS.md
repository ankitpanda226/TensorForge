# Validation status — November 29, 2026

## Verified locally

- CMake CPU Debug configure/build with AppleClang 21.0.0.
- CTest CPU reference suite: passed.
- Bash syntax for setup, sync and Slurm scripts: passed.
- Direct invocation of cook.sbatch without SLURM_JOB_ID: rejected.
- Sync, immutable submission snapshot, sbatch invocation and result fetch: passed against a
  temporary local SSH/Slurm test double using real rsync and tar, including
  repository paths containing spaces.
- Invalid partition input: rejected before connecting.

## COOK configuration

User-supplied module and partition output confirmed cuda/12.6.3,
cmake/3.31.10, ninja/1.13.0 and python/3.10.21. config/modules.sh now loads
these exact module names. gtx is the reported default partition; each partition
has a two-hour maximum. See COOK_ENVIRONMENT.md for the evidence boundaries.

The selected workflow uses the user's password-authenticated Terminal:
code locally, upload a source snapshot, submit via Slurm, download results,
and analyze locally. No SSH key is required. The assistant does not authenticate
to COOK or receive passwords.

## Verified on COOK — job 3741

User downloaded the logs from snapshot 20261129T075043Z-2084787.
The CUDA executable built successfully using NVIDIA CUDA compiler 12.6.85 and
GNU C++ 11.5.0. The CPU reference test and all four GPU correctness cases passed
(1×1×1, 31×17×65, 64×64×64, 127×129×33).

The overall job FAILED with exit code 8 because remote_workflow used the
snapshot basename as its project name. The final benchmark was skipped by the
fail-fast batch script. No completed benchmark CSV or performance conclusion
exists from this job. See RUN_3741.md for the preserved evidence.

## Verified on COOK — job 3742

The corrected snapshot built successfully. All six CTest checks passed and the
final 256×256×256 GEMM benchmark completed with exit status 0. The application
reported a GTX 1080 Ti (compute capability 6.1). Downloaded source hashes matched
local kernel/build/script sources. See RUN_3742.md for measured values and limits.

## Remaining work

Run a wider shape sweep with independent timing repeats before drawing general
performance conclusions. Advanced roadmap features listed in the README remain
unimplemented.

## Snapshot workflow correction — November 29, 2026

The first TensorForge COOK run exposed a basename assumption in the workflow
test: remote snapshots have timestamped directory names. Project identity now
comes from config/project-name instead. Each project's workflow regression
fixture executes from a timestamped folder with spaces in its parent path.
The correction is shared across all three projects.

## Next milestone prepared locally

Added CLI seed/iteration/order controls and a 10-shape benchmark harness with
five trials per shape, varied inputs, randomized task order and rotated kernel
order. The harness preserves failed trials and reports medians/interquartile
spread only after complete success. Three local CTest groups passed, including
reference/CLI checks, benchmark orchestration and remote workflow. Bash syntax
and Git whitespace checks passed.

This updated CUDA source and the full sweep remain uncompiled/unmeasured on
COOK. The earlier job 3742 results apply to its preserved source snapshot.
The next allocation uses t4 and excludes cook033/cook034. See BENCHMARK_SUITE.md.
