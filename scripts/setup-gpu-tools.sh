#!/usr/bin/env bash
# User-directory binary extraction only. No GPU workloads or system changes.
set -euo pipefail
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || {
  echo 'Run on COOK Linux x86_64, not on the local Mac.' >&2; exit 1;
}
command -v curl >/dev/null
command -v sha256sum >/dev/null
BASE="$HOME/.local/opt/cook-gpu-tools/cuda-12.6.3"
mkdir -p "$BASE"
STAGE=$(mktemp -d "$BASE/.setup.XXXXXX")
trap 'rm -rf -- "$STAGE"' EXIT
fetch_tool() {
  local component=$1 version=$2 checksum=$3 executable=$4
  local root="${component}-linux-x86_64-${version}-archive"
  local archive="$STAGE/$root.tar.xz"
  if [[ ! -d "$BASE/$root" ]]; then
    curl --fail --location --show-error --retry 2 --connect-timeout 20 --max-time 1800 \
      "https://developer.download.nvidia.com/compute/cuda/redist/$component/linux-x86_64/$root.tar.xz" \
      --output "$archive"
    printf '%s  %s\n' "$checksum" "$archive" | sha256sum --check -
    tar -xJf "$archive" -C "$STAGE"
    [[ -x "$STAGE/$root/$executable" ]]
    mv -- "$STAGE/$root" "$BASE/$root"
    rm -- "$archive"
  fi
  [[ -x "$BASE/$root/$executable" ]] || {
    echo "Incomplete tool directory: $BASE/$root" >&2; return 1;
  }
  "$BASE/$root/$executable" --version
}
# Pinned to NVIDIA's redistrib_12.6.3.json, including official SHA-256 digests.
fetch_tool cuda_sanitizer_api 12.6.77 \
  6839933c940fe023c133f0e2b41a5d02d4068359a1487ec8bcb82ea9a7237d57 \
  compute-sanitizer/compute-sanitizer
fetch_tool nsight_compute 2024.3.2.3 \
  c37b4e45582a5eef39f5f3b4aee89e8805eac5ce236c960d7a42b97106ceb4d9 ncu
cat > "$STAGE/env.sh" <<'ENV'
# Explicitly sourced by TensorForge; does not modify shell startup files.
export PATH="$HOME/.local/opt/cook-gpu-tools/cuda-12.6.3/cuda_sanitizer_api-linux-x86_64-12.6.77-archive/compute-sanitizer:$HOME/.local/opt/cook-gpu-tools/cuda-12.6.3/nsight_compute-linux-x86_64-2024.3.2.3-archive:$PATH"
ENV
mv -- "$STAGE/env.sh" "$BASE/env.sh"
echo "Tool setup complete: $BASE/env.sh"
echo 'Version checks only; GPU validation and counter permission remain unverified.'
