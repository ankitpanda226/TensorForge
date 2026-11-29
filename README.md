# TensorForge

FP32 GEMM kernel laboratory.

## Implemented milestone

- CUDA naive, shared-memory 16×16/32×32 and register-tiled 64×64 FP32 GEMM
  kernels, with masked ragged tiles. All four custom kernels have passed GPU validation; see docs/RUN_3749.md.
- Independent CPU double-accumulation reference and strict FP32 cuBLAS baseline.
- CUDA event timing after warmup; per-invocation fastest custom kernel selection.
- CSV with dimensions, latency, GFLOP/s and maximum absolute error.

Matrices are contiguous row-major; operation is C = A B, without epilogues.
The cuBLAS call swaps A/B and M/N to express C transpose in column-major storage.
The CPU oracle deliberately limits each dimension to 4096; large cubic references
are expensive. Small and irregular shapes should pass before increasing sizes.

The validated FP32 engine uses SIMT kernels. A separate WMMA FP16-input/FP32-accumulation executable passed GPU validation
in job 3751, with HMMA instructions confirmed in disassembly. Its large-matrix
performance remains well behind matched cuBLAS; see docs/RUN_3751.md. CuTe, cuBLASLt, MoE grouped GEMM, persistent
scheduling, Triton, PTX optimization and cached autotuning remain future work.

## Local checks (Mac or Linux, no CUDA required)

```bash
bash scripts/test-local.sh
```

When Python 3 and rsync are present, CTest also verifies the remote workflow
with a local SSH/Slurm test double. It does not contact COOK.

## GPU build (Linux NVIDIA host, inside an allocation on COOK)

```bash
cmake -S . -B build-gpu -DENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-gpu --parallel 4
ctest --test-dir build-gpu --output-on-failure
./build-gpu/tensorforge 127 129 33
```

Compiler/toolkit compatibility is checked by CMake on the target host. User-supplied
COOK output confirms the CUDA 12.6.3 and CMake 3.31.10 module names; the host
compiler and actual GPU build remain unverified. CUDA 12.6 cannot compile native Blackwell code; use a compatible
newer toolkit for Blackwell, or select a supported T4/1080 Ti allocation.

## COOK remote execution

```bash
bash scripts/cook.sh inspect
# The supplied module names are configured in config/modules.sh.
bash scripts/cook.sh submit t4
bash scripts/cook.sh status
bash scripts/cook.sh fetch
```

SSH uses config/ssh_config for cook.cs.umass.edu and ankitpanda@umass.edu.
Run these scripts in your own Mac Terminal and enter your university password
when SSH prompts. A submit may prompt multiple times (mkdir, upload, submission).
Connect to the university VPN if required. The user selected a dedicated SSH key for convenience; see docs/SSH_KEY_LOGIN.md
for one-time Terminal setup. You still control uploads and jobs. Password
fallback remains available. No passwords or private keys belong in this repository.
The scripts use the SSH config directly and do not change ~/.ssh/config.

Project identity is stored in `config/project-name`, so scripts also work from
timestamped source snapshots.

`submit` syncs source without deleting remote files, creates an independent
source snapshot under ~/gpu-projects/TensorForge/runs/, and queues a 15-minute
single-node Slurm job. Pass a discovered partition name instead of t4 when
needed. The batch file requests 1 GPU(s), four CPUs and 8 GiB RAM.
Existing remote starter directories are preserved. Compilation, GPU inspection,
tests and benchmarks execute inside the allocation. No CUDA_VISIBLE_DEVICES
is set. Job IDs, source checksums, tool versions, topology, validation output,
CSV and exit status are retained. A failed build/test stops the job.

`fetch` retrieves snapshots and results under results/remote/. Check exit-code.txt,
tests.txt, benchmark.csv and Slurm accounting; COMPLETED alone is insufficient.

## Shape-aware selection experiment

Job 3749 validated register64, which improved six training shapes but regressed
four. The new shape-v1 policy chooses a custom implementation from M,N,K before
measurement. Use `--kernel auto` for selection, or the default `--kernel all` to
compare all candidates and the auto alias. CSV rows expose the implementation.
This is a fixed heuristic, not a persistent autotuner.

Job 3750 evaluated the original ten shapes and ten disjoint held-out shapes
in separate profiles. Six trials per shape rotate all six kernel starting
positions, producing 120 processes / 720 samples. Summaries report medians,
spread and selection regret against the custom-kernel oracle. See
docs/SHAPE_SELECTION.md and docs/BENCHMARK_SUITE.md. Job 3750 compiled and passed all nine tests; both profiles completed all
120 trials / 720 samples. Shape-v1 matched the best custom choice on 8/10 unseen
shapes, with 8.64% and 15.49% latency penalties on its two misses. See
docs/RUN_3750.md for results, timing spread and evidence limits. The job defaults to t4 and
excludes cook033/cook034.

## Verified first Tensor Core path

The batch job enables tensorforge_wmma and compares a 16×16 WMMA kernel
with matched FP16-input/FP32-accumulation cuBLAS. It validates against a CPU
reference made from the rounded inputs and records quantization error separately.
Ragged shapes are zero-padded for both backends. The current 60-trial suite reports useful/padded throughput and additional
custom tile work, and saves assembly for Tensor Core inspection.

Job 3751 compiled and passed all 17 checks, completing 40 trials / 80 samples.
The starting direct-load kernel is correct but 10.74× slower than matched
cuBLAS at 1024³. See docs/RUN_3751.md and docs/TENSOR_CORE_MILESTONE.md.

The next experiment adds wmma_shared64, with cooperative shared-memory staging
and reuse across warp tiles. Job 3752 passed all 18 checks and completed 60 trials / 180 samples. Shared WMMA
improved 1024³ by 2.42× over direct WMMA but regressed on eight smaller shapes;
cuBLAS remained 4.48× faster at 1024³. Sanitizer checks did not run because the
tool was not on PATH. See docs/RUN_3752.md for results and limitations, and
docs/WMMA_SHARED_MEMORY.md for the design/work accounting.

## Status and references

Job 3742 compiled on COOK and passed all six tests. See docs/RUN_3742.md for
the first measured GPU baseline and its limits.

See docs/STATUS.md for the actual validation performed, and docs/REFERENCES.md
for the primary API documentation used. GPU measurements are generated only by
successful runs; the measured run is documented with links to its preserved local artifacts.

Job 3753 subsequently passed all 18 tests and six Compute Sanitizer checks;
Nsight Compute was blocked by GPU counter permissions. See docs/RUN_3753.md.
The next ordinary batch run evaluates an experimental mixed-precision selector
on fresh shapes without profiling. `tensorforge_wmma M N K --kernel auto`
opts into the frozen policy; default comparisons remain available. See
docs/WMMA_SELECTION.md for the rule and pending GPU validation.

Job 3754 validated all three auto-selection paths and passed 21/21 tests plus
memcheck/synccheck. Its audited fresh-shape sweep completed 72 processes and
216 samples. The frozen selector chose the fastest custom median on 10/12
shapes; its geometric-mean speedup over always-direct was 1.34×, while matched
cuBLAS remained 2.69× faster. See docs/RUN_3754.md for misses and timing spread.

## Professor's COOK guides

See docs/COOK_GUIDE_REVIEW.md for the reviewed cluster practices, source page
references, resource-selection reasons and shell setup adjustments. User-operated SSH with optional key
convenience remains the selected workflow. Native CUDA jobs use the verified compiler
environment, with all computation inside Slurm and GPU visibility left intact.

## Profiler-tool discovery

From your local TensorForge Terminal:

```bash
ssh -F config/ssh_config cook-gpu 'bash -s' < scripts/inspect-gpu-tools.sh
```

This loads the native CUDA/Python environment and inspects module listings,
Nsight Compute/Compute Sanitizer paths and version output. It runs no GPU target,
requests no GPU, installs nothing and changes no persistent remote files.
A found profiler still needs an allocated test of performance-counter access.
