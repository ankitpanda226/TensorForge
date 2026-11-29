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

These are SIMT FP32 kernels. Tensor Core WMMA/CuTe, cuBLASLt, MoE grouped GEMM,
persistent scheduling, Triton, PTX and cached autotuning remain future work.
The name describes the intended engine, not implemented Tensor Core support.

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
Connect to the university VPN if required. SSH keys are optional and are not
required for the selected password-login workflow. No passwords or private keys belong in this repository.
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

## Next milestone: repeated shape sweep

The updated batch job runs a 10-shape, five-trial benchmark sweep after smoke
tests. Samples include varied input seeds and rotated kernel order; summaries
report median and spread instead of selecting a winner from one sample. See
docs/BENCHMARK_SUITE.md for measurement limits, output files and execution.

Job 3748 passed all eight tests and completed the four-kernel repeated suite;
see docs/RUN_3748.md. cuBLAS had the lowest median latency on 8/10 shapes.
The new five-kernel suite adds register64: a 64×64 block tile with 4×4 output
accumulators per thread, reusing each shared-memory load across multiple FMAs.
Job 3749 compiled and passed all eight tests, and completed all 50 trials / 250
kernel samples. Register64 improved six shapes and regressed four; at 1024³ it
was 2.73× faster than the previous best custom kernel in the same run, while
cuBLAS remained 2.40× faster. See docs/RUN_3749.md for timing spread and compiler
resource usage. The job defaults to t4 and excludes cook033/cook034.

## Status and references

Job 3742 compiled on COOK and passed all six tests. See docs/RUN_3742.md for
the first measured GPU baseline and its limits.

See docs/STATUS.md for the actual validation performed, and docs/REFERENCES.md
for the primary API documentation used. GPU measurements are generated only by
successful runs; the measured run is documented with links to its preserved local artifacts.
