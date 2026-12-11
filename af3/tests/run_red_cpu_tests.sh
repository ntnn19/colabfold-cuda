#!/usr/bin/env bash
# Added by Biomni
# Usage: bash af3/tests/run_red_cpu_tests.sh [path/to/original/af3_red/.../bias.py]
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/af3red-cpu.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
cd "$root"
echo "AF3-ReD CPU validation (does NOT compile or execute CUDA)"
for name in options state; do
  g++ -std=c++17 -O2 -Wall -Wextra -Werror "af3/tests/test_red_${name}.cpp" -o "$tmp/$name"
  "$tmp/$name"
  g++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined \
    -fno-omit-frame-pointer "af3/tests/test_red_${name}.cpp" -o "$tmp/${name}_san"
  ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 "$tmp/${name}_san"
done
python3 af3/tests/test_red_wiring.py
g++ -std=c++17 -pthread -fsyntax-only cpp/featurise/standalone.cpp
bash -n build.sh
if [ "$#" -gt 0 ]; then
  python3 af3/tests/test_red_reference.py --reference "$1" --build-dir "$tmp"
else
  echo "Reference parity NOT RUN: pass the original AF3-ReD bias.py as argument."
fi
echo "CPU validation complete. CUDA build, GPU tests and real inference remain REQUIRED."
