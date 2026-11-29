# Experimental mixed-precision shape selection

Policy `mixed-shape-v1` was frozen after job 3753, using only the ten mixed-
precision training shapes from job 3752. It is a hypothesis for fresh shapes,
not a validated general-purpose performance policy.

Select `wmma_shared64` if all of these hold for logical dimensions:

- M ≥ 128 and N ≥ 128;
- K ≥ 256;
- M × N ≥ 262144.

Otherwise select `wmma16`. The large-square training results motivate this
threshold; they do not establish that output area alone predicts performance
for rectangles. The fresh profile deliberately includes rectangles and ragged
dimensions to test that limitation. No policy selects cuBLAS.

`tensorforge_wmma M N K --kernel auto` chooses before timing, validates only
the selected implementation against the same rounded-input double reference,
and emits its actual name in the existing CSV kernel column. stderr records
the policy identifier and implementation. Default `--kernel all` still runs
both custom kernels and matched cuBLAS, with the existing rotated order.
Input conversion, padding, CPU validation and selection are outside event timing.

## Fresh-shape evaluation

The next ordinary `scripts/cook.sh submit t4` job runs 21 CTest checks, the
installed sanitizer checks, and `wmma_suite.py --profile heldout` with 12 shapes,
six trials each and 50 timing iterations. Both custom candidates and cuBLAS are
measured in each process: 72 processes, 216 samples, 36 summary rows. Two cycles
through the three starting orders are balanced. Raw logs, seeds and failures
are preserved; failures stop the suite. No hardware-counter access is needed.

Fresh shapes (M,N,K):

```
96,80,48       144,160,96      320,320,320      384,512,256
512,384,384    768,768,512     896,640,768      1023,1009,511
128,2048,256   2048,128,256    64,512,2048      256,256,1024
```

These shapes have no overlap with the ten prior WMMA training shapes. Some
dimensions were tested previously in FP32; this is held-out mixed-precision
evaluation, not a claim of never having executed any arithmetic of these shapes.

After fetching results, compare the frozen selected candidate's median against
the best custom median for each shape, report choice counts, ratios and spread,
and compare against matched cuBLAS separately. This estimates candidate-selection
quality using `all` mode. It does not measure selector CPU overhead or a separate
auto-mode timing distribution. Inspect the three auto correctness tests as well.
Do not tune the policy on these results and still call these shapes held out.

Status: job 3754 compiled and passed all 21 tests, including all three auto
paths. The complete 72-process fresh-shape profile was audited; v1 chose the
fastest custom median on 10/12 shapes. See RUN_3754.md for misses, ratios and
measurement limits. These shapes are now consumed evaluation data.
