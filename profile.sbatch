#!/usr/bin/env bash
#SBATCH --job-name=tensorforge-profile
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
find kernels include tests scripts config CMakeLists.txt cook.sbatch profile.sbatch -type d -name __pycache__ -prune -o -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum > "$RUN/source-sha256.txt"
# native requires CMake >=3.24; set CUDA_ARCHITECTURES=61/75/etc. only after checking the assigned GPU.
cmake -S . -B build-gpu -DENABLE_CUDA=ON -DENABLE_WMMA=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-native}" 2>&1 | tee "$RUN/configure.txt"
cmake --build build-gpu --parallel "${SLURM_CPUS_PER_TASK:-4}" 2>&1 | tee "$RUN/build.txt"
srun --ntasks=1 ctest --test-dir build-gpu --output-on-failure 2>&1 | tee "$RUN/tests.txt"
command -v compute-sanitizer > "$RUN/sanitizer-path.txt"
command -v ncu > "$RUN/ncu-path.txt"
compute-sanitizer --version > "$RUN/sanitizer-version.txt"
ncu --version > "$RUN/ncu-version.txt"
for tool in memcheck racecheck synccheck; do
  for shape in '65 63 17' '127 129 33'; do
    read -r m n k <<< "$shape"
    srun --ntasks=1 compute-sanitizer --tool "$tool" --error-exitcode 99 \
      ./build-gpu/tensorforge_wmma "$m" "$n" "$k" --iterations 1 \
      > "$RUN/$tool-$m-$n-$k.txt" 2>&1
  done
done
echo 'All six sanitizer invocations exited zero; inspect summaries before claiming clean checks.' > "$RUN/sanitizer-status.txt"
# Profile one matching launch after the validation launch. Each target process
# still validates all three implementations. Instrumented timings are diagnostic.
for size in 512 1024; do
  for kernel in wmma16 wmma_shared64; do
    name="$kernel-$size"
    if srun --ntasks=1 ncu --kernel-name "$kernel" --kernel-name-base function \
      --launch-skip 1 --launch-count 1 --set full \
      --export "$RUN/$name" \
      ./build-gpu/tensorforge_wmma "$size" "$size" "$size" --iterations 1 \
      > "$RUN/$name-ncu.txt" 2>&1; then
      test -s "$RUN/$name.ncu-rep"
      ncu --import "$RUN/$name.ncu-rep" --page raw --csv > "$RUN/$name-metrics.csv"
    else
      rc=$?
      printf 'Capture failed: %s (exit %s); see its ncu log.\n' "$name" "$rc" > "$RUN/profiler-status.txt"
      exit "$rc"
    fi
  done
done
echo 'Four captures completed; reports require local inspection.' > "$RUN/profiler-status.txt"
date -u +%FT%TZ > "$RUN/end-utc.txt"
