# Shared-memory Tensor Core tiling — validated initial optimization

## Motivation and design

Job 3751 verified the direct-load wmma16 implementation, but at 1024³ it was
10.74× slower than matched cuBLAS. The next experiment adds wmma_shared64 and
retains both original baselines in the same run.

One 128-thread block computes a 64×64 output tile. Four warps each own a 32×32
output region represented by four 16×16 FP32 accumulator fragments. For each
K stage of 32, threads cooperatively load A[64,32] and B[32,64] into shared
memory. Each warp loads two A and two B fragments for each K substage of 16,
then reuses them across four MMA updates.

For a full 64×64×32 region, the cooperative loads request 4096 FP16 elements
versus 16384 elements for independent 16×16 warp tiles, a 4× reduction in the
nominal global load count. Cache effects, synchronization, occupancy and other
factors determine actual performance; no speedup is claimed before measurement.

Shared arrays use A[64,48] and B[32,80], with 16-half row skew. Each array base
and each WMMA tile base is 32-byte aligned, and strides satisfy the WMMA API.
Static shared allocation is 11264 bytes per block. Actual register/spill usage
will be read from compiler output after the allocated build.

## Synchronization and boundaries

Every thread participates in both block barriers per K stage. Warps beyond an
output boundary do not return early: they consume zero-filled shared tiles and
skip only their whole-warp output stores after the final block synchronization.

Input matrices retain the existing ceil-to-16 padding for all three backends.
Cooperative loads beyond those padded inputs explicitly write zero into shared
memory. A final K stage with only 16 valid values supplies 16 more zeros. Output
stores occur only for full 16×16 tiles inside the padded output allocation.
The existing NaN poison and padded-output checks remain in place.

An added 65×63×17 GPU case crosses a partial 64-row output block and uses the
third cyclic order. Existing scalar/ragged/identity/cancellation tests now run
all three implementations. Each WMMA CTest has a 90-second timeout.

When installed, Compute Sanitizer memcheck runs on 65×63×17, followed by
synccheck on 127×129×33. Tool errors return exit status 99 and stop the job.
If the tool is absent, a status file explicitly records that these checks did
not run. No sanitizer success is claimed from local mock tests.

## Precision and work accounting

FP16 inputs, FP32 accumulation/output, the double rounded-input CPU oracle,
5e-4 + 3e-3*abs(reference) tolerance and separate quantization metrics are
unchanged. The new kernel is not part of FP32 shape-v1 dispatch.

The CSV retains useful_gflops = logical 2MNK / time. Its old executed_gflops
column is renamed padded_gflops = 2*Mp*Np*Kp / time: this is padded-problem
work, not a measured count of executed hardware operations. Internal vendor
scheduling is not known.

The new wmma_work_factor column estimates nominal custom MMA work relative to
the supplied ceil16-padded problem:

- wmma16: 1.
- wmma_shared64: ceil(Mp/64)*64 × ceil(Np/64)*64 × ceil(Kp/32)*32 / (Mp*Np*Kp).
- cuBLAS: blank (unknown, not zero).

The factor exposes extra zero work in small/ragged blocks without reporting it
as useful throughput. It is checked by the harness and carried into summaries.
The new manifest schema is version 2. Job 3751's original CSV/schema is preserved;
use its source snapshot to analyze it rather than pretending it has new fields.

## Measurement plan and status

The next single-T4 job requests four CPUs, 8 GiB RAM and 15 minutes, retaining
the documented node exclusions. It runs 18 CTest checks, optional sanitizers,
assembly extraction and a three-way suite of ten shapes × six trials:
60 processes / 180 samples / 30 summary rows. Each cyclic starting position is
used twice per shape, with input seeds and task order recorded. Each sample
averages 50 CUDA-event iterations after three warmups.

Both baselines use identical padded input arrays. Conversions, padding, copies,
reference construction and validation remain outside timing. Compare candidates
within this run, with timing spread; do not substitute historical cuBLAS latency
as the baseline for a new allocation.

Local CTest's five groups passed, including CLI/layout/work-factor helpers,
all benchmark parser/statistics/failure fixtures and the remote workflow.
Job 3752 compiled the new kernel, passed all 18 checks and completed 60 trials /
180 samples. HMMA instructions were verified in its function body. The shared
kernel improved two large shapes but regressed eight others; see RUN_3752.md.
Sanitizer checks did not run because the tool was not found on PATH. Detection
now additionally checks toolkit directories; that fallback is unverified until
another workload runs.

References:
- WMMA alignment, stride and collective participation:
  https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html
- Compute Sanitizer memcheck/synccheck and error-exitcode:
  https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html
