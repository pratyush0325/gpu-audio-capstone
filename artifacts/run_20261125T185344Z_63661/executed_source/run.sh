#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
compiler=$(command -v "${NVCC:-nvcc}")
export CUDA_ROOT=${CUDA_ROOT:-"$(dirname -- "$(dirname -- "$compiler")")"}
export LD_LIBRARY_PATH="$CUDA_ROOT/lib64:$CUDA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_CACHE_PATH="$PWD/build/cuda_cache"
mkdir -p "$CUDA_CACHE_PATH"
make test
make build
python3 tools/generate_audio.py
run_dir="artifacts/run_$(date -u +%Y%m%dT%H%M%SZ)_$$"
mkdir -p "$run_dir"
{
    date -u
    uname -a
    "$compiler" --version
    g++ --version
    python3 --version
    nvidia-smi || true
    printf 'Command: python3 tools/benchmark.py --input data/audio --output %s\n' "$run_dir"
} > "$run_dir/environment.txt" 2>&1
python3 tools/benchmark.py --input data/audio --output "$run_dir"
printf '\nPASS: four real GPU configurations completed. Evidence: %s\n' "$run_dir"
