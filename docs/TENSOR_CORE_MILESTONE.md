# First Tensor Core GEMM path — validated starting implementation

## Scope and precision contract

The new tensorforge_wmma executable uses FP16 inputs with FP32 accumulation and
output. This is a separate precision mode from the existing FP32 SIMT engine and
shape-v1 selector. The FP32 selector does not silently reduce input precision.

The custom wmma16 kernel assigns four warps per block. Each warp computes one
16×16 output tile using nvcuda::wmma fragments and mma_sync. It reads FP16 input
tiles directly from global memory. This is a starting WMMA implementation,
without shared-memory staging, asynchronous pipelines, persistent scheduling,
CuTe or CUTLASS integration.

All M/N/K dimensions are padded upward to a multiple of 16 with zero-valued
FP16 elements. CUDA allocations and tile offsets provide 32-byte-aligned bases;
leading dimensions meet WMMA's stride requirements. The last block can contain
inactive whole warps, with no block-wide barriers or partial-warp WMMA calls.
The kernel writes the full padded FP32 output, which is trimmed for validation.

## Matched numerical validation

Each test generates bounded FP32 inputs, rounds once to FP16 with round-to-nearest,
and converts those stored values back to FP32 to construct the reference.
CPU multiplication accumulates in double precision, then rounds to FP32 output.
The custom kernel and cuBLAS both consume the same padded FP16 arrays and
produce FP32 output. cuBLAS uses cublasGemmEx, CUDA_R_16F inputs, CUDA_R_32F
output, CUBLAS_COMPUTE_32F and CUBLAS_DEFAULT_MATH/default algorithm selection.

Each result must satisfy:

    abs(output-reference) <= 5e-4 + 3e-3 * abs(reference)

This tolerance is explicit and is checked element by element, including finite
values. Maximum absolute error against the rounded-input reference is reported.
Input rounding error and the reference-output difference caused by rounding
are reported separately; they are not described as kernel implementation error.

Before validation, device output is filled with NaN bytes. All padded output
locations must be finite and within 5e-4 of zero, catching missing/incorrect tile
writes outside the logical result. GPU CTest cases include scalar, ragged,
regular, identity and exact-representable cancellation inputs.

## Build and execution

WMMA is opt-in for general builds, preserving the existing SIMT-only build path:

```bash
cmake -S . -B build-gpu -DENABLE_CUDA=ON -DENABLE_WMMA=ON   -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-gpu --parallel 4
ctest --test-dir build-gpu --output-on-failure
./build-gpu/tensorforge_wmma 127 129 33 --seed 9 --order 2
```

Run compilation and GPU work inside Slurm on COOK. The batch file already enables
WMMA and requests one T4, four CPUs, 8 GiB RAM and 15 minutes, excluding the two
nodes with documented device-query failures. Tensor Core capability is the
reason for this T4 request under the supplied guides. Do not use GTX/K80 for
this enabled path; the runtime checks capability and the binary needs sm_70+.

From the local TensorForge directory, use `bash scripts/cook.sh submit t4`.
No SSH keys or automatic remote authentication are required.

## Repeated measurement and artifacts

The updated batch workload runs the full correctness suite and single-shape
SIMT/WMMA smoke checks, then focuses performance measurement on WMMA. It does
not repeat the already evaluated shape-selection profiles by default.

scripts/wmma_suite.py measures the original ten square/ragged/tall/wide/long-K
shapes, four process trials each: 40 trials, 80 kernel samples, 20 summaries.
Inputs vary by recorded seed; the two kernel starting orders are balanced.
Each row averages 50 CUDA-event iterations after three warmups. Conversion,
padding, host/device transfers, oracle construction and validation are excluded
from event timing. This is not end-to-end application latency.

Both backends execute the same padded problem. CSV reports useful GFLOP/s from
logical dimensions and executed GFLOP/s from padded dimensions; summaries also
show padding_work_ratio. Do not conflate higher executed FLOP/s with more useful
work or compare this reduced-precision mode directly with FP32 as equal accuracy.

Artifacts under results/cook-JOBID/ include:

- tests.txt / build.txt: correctness and compiler resource diagnostics.
- wmma-sass.txt / wmma-matrix-instructions.txt: cuobjdump assembly and HMMA/MMA
  matches when the toolkit provides cuobjdump; inspect them to verify generated
  matrix instructions. A source intrinsic alone is not recorded as assembly proof.
- wmma-smoke.csv: a matched 256³ comparison.
- wmma-sweep/manifest.json: precision/tolerance, executable hash, tasks and status.
- wmma-sweep/trials.csv and summary.csv: all errors, padding and timing data.
- wmma-sweep/raw/: per-process outputs and status, preserved on failure.

Failed/missing/duplicate rows, mismatched padding, nonfinite values, inconsistent
throughput or different quantization metrics between baselines fail the harness.
No retries or dropped trials; no summary until full success; no output overwrite.
A killed job may leave a running manifest and must not be treated as successful.

## Validation status

All five local CTest groups passed: FP32 policy/reference, mixed-precision
padding/options/case generation, FP32 benchmark harness, WMMA harness and remote
snapshot workflow. Bash syntax and Git whitespace checks passed. Job 3751 compiled the WMMA source for sm_75, passed all 17 checks and completed
the 40-trial matched-precision sweep. HMMA.1688.F32 instructions were verified in
the custom binary's disassembly. The starting kernel is correct but substantially
slower than cuBLAS on large shapes. See RUN_3751.md for measured timing, errors
and limits. Shared-memory block reuse remains the next optimization.

## Primary references

- NVIDIA CUDA 12.6.3 C++ Programming Guide, section 7.24 (WMMA fragments,
  alignment, leading dimensions, whole-warp participation):
  https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html
- NVIDIA cuBLAS documentation, cublasGemmEx and math/compute types:
  https://docs.nvidia.com/cuda/cublas/index.html

Retrieved November 29, 2026. Installed CUDA/NVIDIA headers and the actual GPU
run remain authoritative for build and behavior verification.

## Next shared-memory variant

The current source adds wmma_shared64 alongside the verified direct-load kernel
and matched cuBLAS. It is pending GPU validation. See WMMA_SHARED_MEMORY.md for
partial-tile handling, nominal work accounting, expanded tests and the updated
60-trial / 180-sample suite. The original job-3751 data and two-way protocol are
preserved as historical evidence; their measured results are unchanged.
