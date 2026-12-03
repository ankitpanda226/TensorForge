# TensorForge

Maintained by [Ankit Panda](https://github.com/ankitpanda226).

CUDA C++ GEMM kernels: FP32 register tiling, FP16/FP32 Tensor Core WMMA, and
shape-based custom-kernel selection, measured against matched cuBLAS baselines.

**Status:** working research prototype; GPU correctness and repeated benchmarks
validated on GTX 1080 Ti and Tesla T4. The agreed portfolio completion pass is validated.

## Implemented

- FP32 naive, shared-memory 16×16/32×32 and register-tiled 64×64 GEMM.
- FP16-input/FP32-accumulation direct, scalar-staged and vector-staged 64×64 WMMA.
- Fixed shape-based selectors; selected implementations are exposed in output.
- Independent CPU double-accumulation references, ragged-shape validation,
  output poisoning and separate input-quantization error accounting.
- Repeated trials with varied inputs, rotated kernel order, raw CSV evidence,
  source/binary hashes, and fail-fast Slurm execution.
- CPU CI and Compute Sanitizer memory, race and synchronization checks.

## Measured results

| Experiment | Hardware / scope | Result |
|---|---|---|
| FP32 register tiling | T4, 1024³, repeated trials | 2.73× faster than the prior best custom kernel; cuBLAS remained faster |
| Shared WMMA | T4, 1024³, six trials | 2.42× faster than direct WMMA; 4.48× slower than matched cuBLAS |
| Frozen WMMA selector | T4, 12 fresh shapes, 72 processes / 216 samples | Fastest custom median on 10/12 shapes; 1.34× geometric-mean speedup over always-direct |
| Latest correctness | T4, job 3754 | 21/21 checks passed; memcheck and synccheck reported zero errors |

These are scoped measurements against our own baselines, not a general claim of
beating cuBLAS. The WMMA selector missed two shapes by 20.55% and 23.53%; matched
cuBLAS was 2.69× faster by geometric mean across the fresh-shape suite. Earlier
racecheck checks reported zero hazards on two boundary shapes. Hardware counters
were unavailable due to cluster permissions; no counter-based bottleneck claims
are made.

[FP32 report](docs/RUN_3749.md) · [Shared WMMA report](docs/RUN_3752.md) ·
[Selector report](docs/RUN_3754.md) · [Sanitizer report](docs/RUN_3753.md) ·
[Published evidence](evidence/README.md)

## Build and run

CPU-only checks on macOS or Linux (CMake ≥3.24, C++17, Python 3; rsync for workflow checks):

```bash
bash scripts/test-local.sh
```

On a Tensor Core-capable NVIDIA GPU with a compatible CUDA toolkit and cuBLAS:

```bash
cmake -S . -B build-gpu -DENABLE_CUDA=ON -DENABLE_WMMA=ON \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-gpu --parallel 4
ctest --test-dir build-gpu --output-on-failure
./build-gpu/tensorforge 256 256 256 --kernel auto
./build-gpu/tensorforge_wmma 512 512 256 --kernel auto
```

Omit `--kernel auto` to compare all candidates. Matrices are contiguous row-major,
C=AB, with dimensions limited to 4096 for reference-validation cost. The WMMA
path zero-pads both custom and cuBLAS inputs to identical multiples of 16 and
validates against the exact FP16-rounded inputs. See [precision details](docs/TENSOR_CORE_MILESTONE.md).

## Reproducible remote execution

COOK scripts upload immutable source snapshots, compile and execute within
Slurm allocations, and download results for local analysis. Edit
`config/ssh_config` for your account and `config/modules.sh` for your environment;
the checked-in configuration documents the development cluster. SSH keys and
passwords are not included.

```bash
bash scripts/cook.sh submit t4
bash scripts/cook.sh status
bash scripts/cook.sh fetch
```

The current batch runs the fresh-shape evaluation described in
[WMMA selection](docs/WMMA_SELECTION.md). It does not require profiling counters.
`profile.sbatch` is a separate diagnostic job; the development cluster denied
counter access in job 3753. [Environment](docs/COOK_ENVIRONMENT.md) ·
[Validation history](docs/STATUS.md) · [References](docs/REFERENCES.md).

## Vectorized staging result

Job **3936** validated the separate vectorized-staging WMMA candidate: **26 checks**,
six sanitizer runs and **64 processes / 256 samples** passed. It improved scalar
shared staging by **1.74x geometric mean** across eight shapes and was fastest
custom on six. Direct WMMA won the two small cases; cuBLAS beat vector on seven
of eight shapes. At 1024 cubed, vector remained 2.55x slower than cuBLAS.

The original kernels and frozen selector remain available. See the
[experiment](docs/VECTOR_STAGING.md), [audited results](docs/RUN_3936.md) and
[comparison CSV](docs/RUN_3936_COMPARISON.csv).

## Next work

Pipelined kernel experiments, broader independent evaluations and
new shape policies. CuTe, Triton, cuBLASLt, grouped MoE GEMM, persistent
scheduling and cached autotuning are not implemented.

Related projects: [WarpKV](https://github.com/ankitpanda226/WarpKV) ·
[CollectiveForge](https://github.com/ankitpanda226/CollectiveForge).
