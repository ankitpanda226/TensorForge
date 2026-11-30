# Validation status — November 29, 2026

## Vectorized WMMA staging verified — job 3936

All 26 checks, six sanitizer runs and 64 processes / 256 samples passed on T4.
All 27 source hashes matched and all 32 summaries were recomputed. Vector staging
improved scalar shared staging by 1.736x geometric mean and was fastest custom
on 6/8 shapes; cuBLAS remained faster than vector on 7/8. The frozen selector is
unchanged. See RUN_3936.md for ranges, precision, quantization and timing limits.

## Vector-staging completion pass prepared — GPU validation pending

The optional tensorforge_vector target compares direct/scalar-shared/vector-shared
WMMA and matched cuBLAS. CPU alignment/tile-coverage and four-candidate parser
checks pass. The vector action prepares 26 regression checks, six sanitizer runs
and 64 processes / 256 samples / 32 summaries. No new speedup is assumed and the
mixed-shape-v1 selector remains frozen. See VECTOR_STAGING.md.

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

## Verified register tiling — job 3749

The register64 FP32 SIMT kernel compiled for sm_75 and passed all eight CTest
checks. The complete five-kernel sweep produced 50 trials and 250 unique kernel
samples with exit status 0. Source hashes and recomputed summaries matched.

Within the same run, register64 improved on prior custom candidates in 6/10
shapes, including 2.73× lower median latency at 1024³. It regressed in four
smaller/narrow-output cases, and cuBLAS remained faster for large GEMMs.
ptxas reported 64 registers/thread, 8448 shared bytes/block and zero spill bytes.
See RUN_3749.md for exact comparisons, spread and limitations.

## Next work

Build shape-aware candidate selection and test on held-out shapes before claiming
an adaptive GEMM engine. Keep the earlier kernels available for small outputs.
Tensor Core and other advanced roadmap features remain unimplemented.

## Verified shape-aware selection — job 3750

The modified CUDA dispatch compiled and all nine CTest checks passed. Training
and held-out profiles both completed (120 process trials / 720 samples). Source
hashes, summary recomputation, trial uniqueness and cyclic order coverage matched.

The unchanged shape-v1 rule selected the best custom implementation by median
on 10/10 training shapes and 8/10 held-out shapes. Its two held-out misses cost
8.64% and 15.49% by candidate median. Measured auto-alias timing also shows
variability; it is not a CPU dispatch-overhead measurement. See RUN_3750.md.

The held-out set is now consumed evaluation data. Keep the frozen policy and
its reported misses; any revised policy needs a new version and fresh evaluation
shapes. Tensor Core, grouped MoE and other advanced capabilities remain future work.

## Professor-guide review — November 29, 2026

Read both supplied COOK guides and reviewed execution, resource usage, GPU
visibility, storage, authentication and module setup. See COOK_GUIDE_REVIEW.md
for page references and differences. Batch scripts now keep nounset disabled
through profile/module setup and bound CPU-library threads to the allocation.
These shell edits are locally checked; execution on COOK remains pending the
next actual workload, with no extra GPU job requested solely for this review.

## Verified first Tensor Core execution — job 3751

The WMMA executable compiled for sm_75 and passed all 17 CTest checks. The
matched-precision sweep completed 40 trials / 80 unique samples with exit 0.
Source hashes and recomputed summaries matched. Disassembly contains
HMMA.1688.F32 instructions; ptxas reports 64 registers/thread and no spills.

WMMA output passed the rounded-input CPU oracle with maximum absolute error
3.81469727e-5. Input/output-reference quantization effects were recorded
separately. At 1024³ the initial custom kernel took 1.203 ms versus 0.112 ms for
matched cuBLAS (10.74× slower). It is a correct starting kernel, not a large-GEMM
performance win. See RUN_3751.md for all shapes, errors, padding and limits.

## Next optimization

Add shared-memory block tiling and reuse across WMMA warp tiles, retaining the
verified direct-load kernel and matched cuBLAS. Any speedup must be measured
with the same precision, padding and correctness checks. Grouped MoE, persistent
scheduling and the broader advanced roadmap remain unimplemented.

## Verified shared-memory WMMA — job 3752

The shared-memory kernel compiled for sm_75 and passed all 18 CTest checks.
The schema-2 sweep completed 60 trials / 180 samples with exit status 0; source
hashes and all recomputed summaries matched. HMMA instructions were verified
inside the new kernel's disassembly. ptxas reported 72 registers/thread,
11264 shared bytes/block and no spills.

Within the same run, shared WMMA improved 512³ by 1.48× and 1024³ by 2.42×
against direct WMMA, while regressing on eight smaller/narrow-output shapes.
At 1024³ it remained 4.48× slower than matched cuBLAS. Largest observed numerical
error against the rounded-input reference was 4.00543213e-5. See RUN_3752.md.

Compute Sanitizer was not found on PATH; memcheck/synccheck did not run. The
batch script now also searches the installed toolkit directories, with syntax
checks locally; this fallback has not executed remotely. No new allocation is
requested solely for that detection change.

## Next work

Keep both custom mixed-precision candidates. Use profiler evidence to guide
further optimization, and use fresh shapes before evaluating a mixed-precision
selection policy. The FP32 shape-v1 policy is unchanged. Grouped MoE/persistent
scheduling and other roadmap capabilities remain unimplemented.

## SSH convenience configuration

User chose a dedicated SSH key while keeping user-operated uploads/jobs. The
project config now references ~/.ssh/id_ed25519_cook with macOS agent/keychain
support. Both key files were absent at inspection; creation, public-key upload
and authentication remain pending the user's Terminal steps. No encryption
settings or warning suppression changed. See SSH_KEY_LOGIN.md.

## SSH key verified in user Terminal

User-supplied output showed SSH_OK for the project configuration with BatchMode
on after key creation/public-key installation/agent loading. User-operated
uploads and jobs remain the chosen workflow. No warning suppression or server
SSH configuration change was made.

## Standalone tool setup prepared

User metadata inspection found neither Nsight Compute nor Compute Sanitizer in
the inspected shared paths. A user-directory extraction script is prepared from
NVIDIA's CUDA 12.6.3 archive manifest. Both archive hashes and executable paths
were verified locally. Remote installation, sanitizer execution and profiler
counter access remain pending. See GPU_TOOLS.md.

## User-directory tools installed — November 29, 2026

User Terminal output confirms both pinned archive checksums passed on COOK.
Compute Sanitizer reports 2024.3.0.0; Nsight Compute CLI reports 2024.3.2.0.
These are the executable versions inside CUDA component 12.6.77 and Nsight
archive 2024.3.2.3 respectively. Version queries completed successfully.

A separate `profile.sbatch`, submitted with `scripts/cook.sh profile t4`, now
reuses immutable snapshots and ordinary fetch/status commands. It requests one
T4 for at most 15 minutes, runs CTest, six sanitizer invocations, and four
one-launch full-section captures (two custom kernels at 512³/1024³). Failures
stop the job and preserve logs. No remote GPU validation of these tools or
performance-counter access has occurred yet.

## Sanitizer validation and profiling restriction — job 3753

All 18 correctness tests and six sanitizer invocations passed on cook053/T4.
Memcheck and synccheck reported zero errors; racecheck reported zero hazards,
errors and warnings for both tested boundary shapes. All 29 source manifest
hashes matched. The first Nsight Compute capture failed with ERR_NVGPUCTRPERM;
the remaining captures were skipped and the job exited 1. No hardware-counter
performance claims can be made. See RUN_3753.md for evidence, coverage limits
and an optional unsent administrator request. No identical retry is needed.

## Mixed-precision selection prepared

An opt-in `--kernel auto` selects a custom WMMA implementation before timing
using the frozen mixed-shape-v1 rule. Default all-candidate comparisons are
unchanged. The next ordinary batch job evaluates 12 disjoint WMMA shapes in
72 processes/216 samples and checks three GPU auto paths. Counter profiling is
not attempted. GPU compilation, auto correctness and policy performance remain
pending. See WMMA_SELECTION.md for the frozen rule and evaluation boundaries.

## Fresh-shape evaluation verified — job 3754

All 21 tests passed and memcheck/synccheck reported zero errors. All 72 processes,
216 unique samples and 36 recomputed summaries were audited. All 24 non-cache
source hashes matched. Mixed-shape-v1 chose the fastest custom median on 10/12
fresh shapes, with 20.55% and 23.53% penalties on its two misses. Geometric-mean
latency gap to the best custom choice was 1.03374×; speedup over always-direct
was 1.34351×. Matched cuBLAS remained 2.68749× faster by the corresponding
geometric mean. See RUN_3754.md and RUN_3754_SELECTION.csv for scope and spread.
The policy remains frozen. Generated Python caches are now excluded from
uploads, immutable snapshots and source manifests.
