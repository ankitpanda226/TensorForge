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

## Verified repeated benchmark — job 3748

The CLI/timing changes compiled and all eight CTest checks passed on Tesla T4.
The sweep manifest is complete: 50 process trials, 200 unique kernel samples,
40 summary rows, exit code 0. Source hashes matched the local source before the
next optimization. All numeric summaries were independently recomputed from
trials.csv. See RUN_3748.md for medians/spread and limits. cuBLAS had the lowest
median latency on 8/10 shapes.

## Next optimization prepared locally

Added register64, an FP32 SIMT kernel using 64×64 output blocks, K tiles of 16,
256 threads and 4×4 accumulators per thread. Shared A is padded, and per-thread
shared-memory loads feed multiple FMAs. The GPU correctness cases include
partial 64×64 output tiles and partial K tiles. They have not yet executed for
this kernel. The next five-kernel suite runs 50 trials and 250 samples, with all
five cyclic starting positions represented once per shape. Build output will
include ptxas register/spill information.

Updated CLI validation, harness/failure/summary tests and remote workflow passed
three local CTest groups. Bash syntax and Git whitespace checks passed.
The new CUDA kernel remains uncompiled/unmeasured on COOK. The next allocation
uses t4 and excludes cook033/cook034. Tensor Core and other roadmap features
remain unimplemented.
