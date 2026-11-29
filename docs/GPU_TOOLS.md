# User-directory GPU tools

The user's November 29 software inspection found neither `ncu` nor
`compute-sanitizer` in PATH or the inspected shared installation paths.
This does not prove they are absent everywhere on COOK.

`scripts/setup-gpu-tools.sh` downloads NVIDIA's Linux x86_64 archives for CUDA
12.6.3 into `~/.local/opt/cook-gpu-tools/cuda-12.6.3`. It verifies pinned SHA-256
digests before extraction, preserves the packaged libraries and licenses, and
queries only tool versions. No sudo, driver changes, startup-file edits, GPU
queries or computation are performed. Download size is about 439 MB, with
additional space required for extracted tools. Existing tool directories are
reused; the initial verified extraction is the integrity boundary.

Versions and hashes come from NVIDIA's official manifest:
https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.6.3.json

- Compute Sanitizer component `cuda_sanitizer_api`: 12.6.77, 9,756,336 bytes.
- Nsight Compute: 2024.3.2.3, 429,295,908 bytes.

Both archives were downloaded locally, their SHA-256 values matched the manifest,
and their executable paths were checked in the archive listings. These Linux
binaries have not been executed locally on macOS. User Terminal subsequently confirmed both checksums and successful version queries.

Run from the local TensorForge repository:

```bash
ssh -F config/ssh_config cook-gpu 'bash -s' < scripts/setup-gpu-tools.sh
```

TensorForge's module configuration sources the generated environment file when
present. The existing Slurm batch script can then find Compute Sanitizer. Run
all sanitizer targets and profiler targets in Slurm allocations. Tool version
success does not establish GPU compatibility or performance-counter permission.
Do not compare instrumented execution times with ordinary benchmark timings.

NVIDIA documents binary archives and their manifests/checksums in its
[Linux installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#tarball-and-zip-archive-deliverables).
If profiling returns `ERR_NVGPUCTRPERM`, preserve the log and ask the cluster
administrator about permitted profiling. Do not change driver restrictions or
run sudo. NVIDIA explains this permission requirement in its
[profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#faq).

## Slurm diagnostics

Submit `bash scripts/cook.sh profile t4`, then use the ordinary `status` and
`fetch` actions. The separate profile job avoids repeating the timing sweep.
It checks both custom kernels and cuBLAS using memcheck, racecheck and synccheck
on 65×63×17 and 127×129×33. All tool errors stop the job. Inspect actual
sanitizer summaries before treating zero exit codes as complete coverage.

Nsight captures one matching launch after skipping the validation launch for
each custom kernel at 512³ and 1024³. Full-section collection may replay each
launch. Native `.ncu-rep`, raw CSV metrics and stdout/stderr are saved. These
are diagnostics, not replacements for ordinary benchmark measurements. The
profiler exits on its first failure, preserving the error and exit status.

CLI filtering and capture options follow the
[2024.3 official reference](https://archive.docs.nvidia.com/nsight-compute/2024.3/NsightComputeCli/index.html).
