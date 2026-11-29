# Shape-aware custom kernel selection — shape-v1

## Frozen policy

This is a deterministic custom-kernel heuristic designed from job 3749's ten
T4 training shapes. It is fixed before any timing on the held-out shapes.
It does not benchmark candidates at dispatch time or maintain an autotuning
cache. All candidate kernels remain available by name.

Given positive M,N,K, let blocks = ceil(M/64) × ceil(N/64):

1. If K >=64 and blocks >=16, choose register64.
2. Otherwise, if K <64 or (K >=512 and blocks <=4), choose naive.
3. Otherwise, choose tiled16.

The rule models register reuse and limited parallelism on small output grids.
Job 3750 evaluated it on the frozen held-out T4 shapes: it matched the best
custom choice on 8/10. Other GPU models remain untested. The existing
tiled32 candidate is retained in evaluation even though shape-v1 never selects
it. cuBLAS remains the separately measured vendor baseline.

## Use

```bash
./build-gpu/tensorforge 192 192 192 --kernel auto
./build-gpu/tensorforge 192 192 192 --kernel register64
```

Default --kernel all measures naive, tiled16, tiled32, register64, cuBLAS and an
explicit auto row. The CSV's implementation column records the kernel actually
launched, including the chosen custom implementation for auto. A stderr line
records the policy version. CPU policy choice occurs before event timing;
the reported latency does not measure CPU dispatch overhead or end-to-end GEMM.
Every reported row validates output against the independent CPU reference.

## Frozen evaluation split

Training shapes are the original ten shapes from job 3749. Held-out shapes are:

32×32×64, 96×96×96, 128×64×1024, 192×192×192, 384×384×384,
511×513×129, 1024×128×256, 128×1024×256, 63×65×17, 256×256×1024.

The sets are disjoint and recorded in scripts/benchmark_suite.py. The next
allocated job executes both profiles separately, each with six trials per shape,
50 timed iterations and all six cyclic starting positions once per shape.
That is 120 total process trials and 720 rows across two complete profiles.
Trial inputs vary by seed; task order is deterministically shuffled and saved.

summary.csv records the auto implementation and regret_vs_best_custom:

    auto median latency / minimum median latency among the four custom candidates

A ratio above one indicates a gap to the measured custom oracle. Timing spread
may also make the auto alias faster/slower than its separately measured physical
candidate. Report that variability rather than clamping regret to one. The
oracle is computed only during analysis and does not drive the frozen decision.
Comparisons with cuBLAS remain separately visible.

If the policy is revised after observing these held-out results, this set is
consumed validation data. Use a new policy version and a new held-out set for
any subsequent generalization claim.

## Status

Job 3750 compiled the CUDA dispatcher and passed all nine CTest checks, including
auto correctness. Both profiles completed all 120 trials / 720 samples. Shape-v1
matched the best custom implementation on 10/10 training and 8/10 held-out shapes.
See RUN_3750.md for its misses and variability. The policy remains unchanged, and
the held-out set is now consumed evaluation data. No general speedup or portable
autotuning claim is made.
