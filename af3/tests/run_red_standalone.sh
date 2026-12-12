#!/usr/bin/env bash
# Added by Biomni. Framework-free native regression workflow.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
cuda=0; sanitize=0
for arg in "$@"; do
  case "$arg" in
    --cuda) cuda=1 ;;
    --memcheck) cuda=1; sanitize=1 ;;
    *) echo "Usage: $0 [--cuda] [--memcheck]" >&2; exit 2 ;;
  esac
done
tmp="$(mktemp -d "${TMPDIR:-/tmp}/af3red-native.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
CXX="${CXX:-g++}"
echo "Native CPU tests: $("$CXX" --version | head -1)"
for test in options state independent compat_rng compat_msa compat_sampler; do
  echo "BUILD/RUN test_red_$test"
  "$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
    "af3/tests/test_red_$test.cpp" -o "$tmp/test_$test"
  "$tmp/test_$test"
done
# Compile the actual production struct/parser without including CUDA kernels.
awk '/^struct DiffusionOptions / { emit=1 }
     /^\/\/ The denoised estimate/ { emit=0 }
     emit { print }' af3/src/sampler.cuh > "$tmp/red_sampler_parser.inc"
test -s "$tmp/red_sampler_parser.inc"
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -I"$tmp" \
  af3/tests/test_red_compat_parser.cpp -o "$tmp/test_parser"
"$tmp/test_parser"
bash af3/tests/test_red_trace_compare.sh
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -pedantic \
  af3/tools/compare_red_traces.cpp -o "$tmp/compare_red_traces"
if (( cuda )); then
  command -v nvcc >/dev/null
  nvcc --version
  for test in cuda_reference compat_sampler; do
    src="af3/tests/test_red_$test.cu"
    for mode in precise fast; do
      flags=()
      [[ "$mode" != fast ]] || flags+=(--use_fast_math)
      echo "BUILD/RUN CUDA $test $mode"
      nvcc -std=c++17 -O2 -lineinfo "${flags[@]}" "$src" -o "$tmp/gpu_$test"
      "$tmp/gpu_$test"
      if (( sanitize )); then
        compute-sanitizer --tool memcheck --error-exitcode 99 "$tmp/gpu_$test"
      fi
    done
  done
fi
echo "PASS requested native suite; no frameworks or model weights executed."
