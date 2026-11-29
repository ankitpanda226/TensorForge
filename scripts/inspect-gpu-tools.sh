#!/usr/bin/env bash
# Read-only software metadata inspection on the login node. No GPU queries,
# profiling targets, benchmarks, package installs or persistent changes.
set -eo pipefail
set +u
. /etc/profile
module purge
module load cuda/12.6.3 python/3.10.21
if [ -f "$HOME/.local/opt/cook-gpu-tools/cuda-12.6.3/env.sh" ]; then
    source "$HOME/.local/opt/cook-gpu-tools/cuda-12.6.3/env.sh"
fi
module list 2>&1
printf '\nAvailable modules (for profiler-specific packages):\n'
module -t avail 2>&1
python3 - <<'PY'
from pathlib import Path
import os
import shutil
import subprocess

nvcc=shutil.which('nvcc')
if not nvcc:
    raise SystemExit('nvcc not found after CUDA module load')
root=Path(nvcc).resolve().parents[1]
print('\nCUDA_ROOT',root)
patterns={
    'ncu':(
        str(root/'nsight-compute*/ncu'),
        str(root/'nsight-compute*/target/linux-desktop-glibc_2_11_3-x64/ncu'),
        '/nfs/opt/modules/software/nsight-compute/*/ncu',
        '/nfs/opt/modules/software/nsight-compute*/ncu',
        '/opt/nvidia/nsight-compute/*/ncu',
        '/opt/nvidia/nsight-compute*/ncu'),
    'compute-sanitizer':(
        str(root/'compute-sanitizer/compute-sanitizer'),
        str(root/'bin/compute-sanitizer'),
        str(root/'extras/compute-sanitizer/compute-sanitizer'))}
import glob
for tool,globs in patterns.items():
    candidates=[]
    found=shutil.which(tool)
    if found:candidates.append(Path(found))
    for pattern in globs:
        candidates.extend(Path(path) for path in sorted(glob.glob(pattern)))
    seen=set();available=[]
    for candidate in candidates:
        actual=candidate.resolve()
        if actual in seen or not actual.is_file() or not os.access(actual,os.X_OK):continue
        seen.add(actual);available.append(candidate)
    print('\nTOOL',tool)
    if not available:
        print('STATUS not_found_in_inspected_paths')
        continue
    for candidate in available:
        print('PATH',candidate)
        try:
            result=subprocess.run([str(candidate),'--version'],capture_output=True,text=True,timeout=10)
            print('VERSION_EXIT',result.returncode)
            print((result.stdout+result.stderr).strip())
        except (subprocess.TimeoutExpired,OSError) as error:
            print('VERSION_QUERY_FAILED',str(error))
print('\nSoftware inspection complete. No GPU computation or profiling performed.')
print('Profiler availability/version does not establish performance-counter permission.')
PY
