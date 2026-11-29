#!/usr/bin/env bash
#SBATCH --job-name=tensorforge-wmma
#SBATCH --nodes=1
#SBATCH --partition=t4
#SBATCH --exclude=cook033,cook034
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out

set -eo pipefail
# Keep profile/Lmod initialization compatible with the professor guide.
set +u
: "${SLURM_JOB_ID:?Submit via sbatch; no workloads on the login node}"
. /etc/profile
cd "${SLURM_SUBMIT_DIR:?}"
RUN="$PWD/results/cook-$SLURM_JOB_ID"
mkdir -p "$RUN"
exec > >(tee "$RUN/run.log") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN/exit-code.txt"' EXIT
source config/modules.sh
set -u
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
command -v nvcc >/dev/null || { echo 'nvcc missing: configure config/modules.sh with verified COOK module names'; exit 1; }
date -u +%FT%TZ > "$RUN/start-utc.txt"
module list > "$RUN/modules.txt" 2>&1 || true
nvcc --version > "$RUN/nvcc.txt"
cmake --version > "$RUN/cmake.txt"
srun --ntasks=1 nvidia-smi > "$RUN/gpus.txt"
srun --ntasks=1 nvidia-smi topo -m > "$RUN/topology.txt"
find kernels include tests scripts config CMakeLists.txt cook.sbatch -type d -name __pycache__ -prune -o -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum > "$RUN/source-sha256.txt"
# native requires CMake >=3.24; set CUDA_ARCHITECTURES=61/75/etc. only after checking the assigned GPU.
cmake -S . -B build-gpu -DENABLE_CUDA=ON -DENABLE_WMMA=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-native}" 2>&1 | tee "$RUN/configure.txt"
cmake --build build-gpu --parallel "${SLURM_CPUS_PER_TASK:-4}" 2>&1 | tee "$RUN/build.txt"
srun --ntasks=1 ctest --test-dir build-gpu --output-on-failure 2>&1 | tee "$RUN/tests.txt"
srun --ntasks=1 ./build-gpu/tensorforge 256 256 256 > "$RUN/benchmark.csv"
# Preserve assembly for the custom binary when the toolkit supplies cuobjdump.
if command -v cuobjdump >/dev/null; then
  cuobjdump --dump-sass ./build-gpu/tensorforge_wmma > "$RUN/wmma-sass.txt"
  grep -E 'HMMA|MMA\.' "$RUN/wmma-sass.txt" > "$RUN/wmma-matrix-instructions.txt" || true
fi
# Run memory/synchronization checks when the installed toolkit provides them.
SANITIZER=$(command -v compute-sanitizer || true)
if [ -z "$SANITIZER" ]; then
  CUDA_TOOLKIT_ROOT=$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)
  for candidate in "$CUDA_TOOLKIT_ROOT/compute-sanitizer/compute-sanitizer" "$CUDA_TOOLKIT_ROOT/bin/compute-sanitizer"; do
    if [ -x "$candidate" ]; then SANITIZER="$candidate"; break; fi
  done
fi
if [ -n "$SANITIZER" ]; then
  printf '%s\n' "$SANITIZER" > "$RUN/sanitizer-path.txt"
  srun --ntasks=1 "$SANITIZER" --tool memcheck --error-exitcode 99 \
    ./build-gpu/tensorforge_wmma 65 63 17 --iterations 1 > "$RUN/wmma-memcheck.txt" 2>&1
  srun --ntasks=1 "$SANITIZER" --tool synccheck --error-exitcode 99 \
    ./build-gpu/tensorforge_wmma 127 129 33 --iterations 1 > "$RUN/wmma-synccheck.txt" 2>&1
else
  echo 'compute-sanitizer not found on PATH or in toolkit directories; memory/synchronization tooling not run' > "$RUN/sanitizer-status.txt"
fi
srun --ntasks=1 ./build-gpu/tensorforge_wmma 256 256 256 > "$RUN/wmma-smoke.csv"
srun --ntasks=1 python3 scripts/wmma_suite.py --executable ./build-gpu/tensorforge_wmma \
  --output "$RUN/wmma-heldout" --profile heldout --trials 6 --iterations 50 2>&1 | tee "$RUN/wmma-progress.txt"
date -u +%FT%TZ > "$RUN/end-utc.txt"
