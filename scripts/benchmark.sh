#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

side="${UNLIMITED_SVG_BENCH_SIDE:-1024}"
tokens="${UNLIMITED_SVG_BENCH_TOKENS:-512}"
image="${UNLIMITED_SVG_BENCH_IMAGE:-tests/fixtures/simple-icon.png}"

if [[ ! -x target/release/unlimited-svg ]]; then
  CUDARC_CUDA_VERSION="${CUDARC_CUDA_VERSION:-13040}" \
    cargo build --release --features cuda --bin unlimited-svg
fi

echo "Checkpoint: baidu/Unlimited-SVG pinned snapshot"
echo "Device: NVIDIA CUDA, side: ${side}, max_new_tokens: ${tokens}, image: ${image}"
echo "The CLI reports load time separately from inference time and generation throughput."
rm -f /tmp/unlimited-svg-benchmark.svg /tmp/unlimited-svg-benchmark.txt
if target/release/unlimited-svg \
  --device cuda \
  --image-side "$side" \
  --max-new-tokens "$tokens" \
  --output /tmp/unlimited-svg-benchmark.svg \
  "$image"; then
  :
elif [[ -f /tmp/unlimited-svg-benchmark.txt ]]; then
  echo "Generation ended without a complete SVG; timing is still recorded above."
else
  exit 1
fi
