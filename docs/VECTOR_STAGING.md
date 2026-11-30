# Vectorized shared-WMMA staging experiment

Validated by job 3936: all 26 checks and six sanitizer runs passed. All 64
processes / 256 samples / 32 summaries were audited. Vector staging improved
1.736x over scalar staging by equal-shape geometric mean, while direct WMMA
remained faster on two small shapes and cuBLAS beat vector on seven of eight.
See RUN_3936.md for ranges, precision and comparison limits.

The new tensorforge_vector executable retains direct WMMA, scalar-staged shared
WMMA and matched cuBLAS, and adds wmma_vector64. It uses the same 64x64 output
block, four warps, 32-wide K stage and 48/80-half shared strides as wmma_shared64.
Only cooperative staging changes: each uint4 transfer copies eight FP16 values.
All row strides are multiples of sixteen FP16 values, chunk offsets are multiples
of eight, and shared bases are explicitly aligned. Whole out-of-range chunks are
zeroed. Padded K/N dimensions are multiples of sixteen, so a valid eight-value
chunk cannot cross a padded row boundary. The CPU layout check verifies every
shared-tile element is covered exactly once and each vector destination is aligned.

CUDA's [size/alignment requirements](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#device-memory-accesses)
and [vector alignment table](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#vector-types-alignment-requirements-in-device-code)
require natural 16-byte alignment for uint4. GPU timing evidence is recorded in RUN_3936.md; source vectorization alone
does not establish reduced memory traffic or a bottleneck diagnosis.

The original tensorforge_wmma three-candidate output and frozen mixed-shape-v1
selector are retained. The experimental executable has four rotated candidates;
it does not change the selector or claim fresh held-out policy performance.
FP16 inputs, FP32 accumulation/output, CPU double references of FP16-rounded
inputs, padding and quantization metrics remain matched across all candidates.

```bash
bash scripts/cook.sh vector t4
```

The job requests one T4/four CPUs/8 GiB/15 minutes. It runs all 26 regression
checks, six sanitizer invocations (memcheck/racecheck/synccheck on two boundaries),
and an eight-shape/eight-process comparison: 64 processes, 256 samples and
32 summary rows. Four cyclic orders each occur twice, with 50 measured calls
after three warmups. All timing, errors, failures and outliers are retained.
The user-directory sanitizer from the earlier setup is required, not skipped.
The benchmark parser shares precision/work-accounting logic with the original
suite while explicitly selecting four candidate names.

Cases include two ragged boundaries, 256/1024 squares, the previously missed
384x512x256 shape, a 768x768x512 case and two narrow output orientations. These
are experiment workloads, not a new held-out selector evaluation. Compare the
new candidate against scalar staging and cuBLAS within the same run, retain
regressions, and make no improvement claim before audit.
