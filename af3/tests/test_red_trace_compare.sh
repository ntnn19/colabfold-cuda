#!/usr/bin/env bash
# Added by Biomni.
# Native standalone CLI fixture test. Requires only Bash, g++, and coreutils.
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
temp_root=$(mktemp -d "${TMPDIR:-/tmp}/red trace compare.XXXXXX")
trap 'rm -rf -- "$temp_root"' EXIT
compiler=${CXX:-g++}
comparator="$temp_root/compare red traces"
writer="$temp_root/write fixtures"
reference="$temp_root/reference traces"
candidate="$temp_root/candidate traces"
log="$temp_root/command output.txt"

"$compiler" -std=c++17 -O2 -Wall -Wextra -Werror -pedantic \
    "$repo_root/af3/tools/compare_red_traces.cpp" -o "$comparator"

cat > "$temp_root/write_fixtures.cpp" <<'CPP'
// Added by Biomni.
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
const char* first = "0000_seed_7_00_input_step_0000.f32";
const char* second = "0000_seed_7_01_state_step_0001.f32";
const char* integers = "0001_seed_23_00_indices_step_0000.u32";
const char* chunked = "0002_seed_99_00_chunk_step_0000.f32";

void words(const fs::path& path, const std::vector<std::uint32_t>& data) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("open failed");
    for (std::uint32_t word : data) {
        // Explicit little-endian bytes, independent of the fixture host.
        for (unsigned shift = 0; shift < 32; shift += 8)
            out.put(static_cast<char>((word >> shift) & 0xffu));
    }
    out.close();
    if (!out) throw std::runtime_error("write failed");
}

void floats(const fs::path& path, const std::vector<float>& data) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                  "IEEE-754 binary32 required");
    std::vector<std::uint32_t> bits;
    for (float value : data) {
        std::uint32_t word;
        std::memcpy(&word, &value, 4);
        bits.push_back(word);
    }
    words(path, bits);
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("expected mode and directory");
        const std::string mode(argv[1]);
        const fs::path dir(argv[2]);
        fs::create_directories(dir);
        if (mode == "baseline") {
            floats(dir / first, {0, 1, -2, 4});
            floats(dir / second, {0.125f, -0.25f, 5});
            words(dir / integers, {0, 0x01020304u, 0xffffffffu});
            floats(dir / chunked, std::vector<float>(16386, 0));
            std::ofstream(dir / "metadata.txt") << "ignored metadata\n";
        } else if (mode == "near") {
            floats(dir / first, {1e-5f, 1.00003f, -2, 4});
        } else if (mode == "diff") {
            floats(dir / first, {0, 1.25f, -3, 4});
        } else if (mode == "late") {
            auto values = std::vector<float>(16386, 0);
            values[16385] = 4;
            floats(dir / chunked, values);
        } else if (mode == "integer") {
            words(dir / integers, {0, 0x01020305u, 0xffffffffu});
        } else if (mode == "integer_boundary") {
            words(dir / integers, {0, 0x01020304u, 0xfffffffeu});
        } else if (mode == "nan") {
            words(dir / first, {0, 0x7fc00000u, 0xc0000000u, 0x40800000u});
        } else if (mode == "inf") {
            words(dir / first, {0x7f800000u, 0x3f800000u, 0xc0000000u, 0x40800000u});
        } else if (mode == "negative_inf") {
            words(dir / first, {0xff800000u, 0x3f800000u, 0xc0000000u, 0x40800000u});
        } else if (mode == "short") {
            floats(dir / first, {0, 1, -2});
        } else if (mode == "long") {
            floats(dir / first, {0, 1, -2, 4, 5});
        } else if (mode == "malformed") {
            std::ofstream out(dir / first, std::ios::binary);
            out.write("abc", 3);
        } else if (mode == "malformed_integer") {
            std::ofstream out(dir / integers, std::ios::binary);
            out.write("abcde", 5);
        } else if (mode == "empty_file") {
            words(dir / first, {});
        } else if (mode == "signed_zero") {
            words(dir / first, {0x80000000u, 0x3f800000u, 0xc0000000u, 0x40800000u});
        } else if (mode == "relative_reference") {
            floats(dir / first, {1});
        } else if (mode == "relative_candidate") {
            floats(dir / first, {2});
        } else {
            throw std::runtime_error("unknown mode");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
CPP
"$compiler" -std=c++17 -O2 -Wall -Wextra -Werror -pedantic \
    "$temp_root/write_fixtures.cpp" -o "$writer"

checks=0
expect_status() {
    local expected=$1
    shift
    local actual=0
    "$@" > "$log" 2>&1 || actual=$?
    if [[ $actual -ne $expected ]]; then
        printf 'Expected exit %s, got %s for:' "$expected" "$actual" >&2
        printf ' %q' "$@" >&2
        printf '\n' >&2
        cat "$log" >&2
        exit 1
    fi
    checks=$((checks + 1))
}
contains() {
    if ! grep -F -- "$1" "$log" > /dev/null; then
        printf 'Missing diagnostic: %s\n' "$1" >&2
        cat "$log" >&2
        exit 1
    fi
}
reset_fixtures() {
    rm -rf -- "$reference" "$candidate"
    "$writer" baseline "$reference"
    "$writer" baseline "$candidate"
}
compare() {
    "$comparator" "--reference=$reference" "--candidate=$candidate" "$@"
}
first="0000_seed_7_00_input_step_0000.f32"
second="0000_seed_7_01_state_step_0001.f32"
integers="0001_seed_23_00_indices_step_0000.u32"

reset_fixtures
printf 'different metadata\n' > "$candidate/metadata.txt"
printf '{"ignored": true}\n' > "$candidate/extra metadata.json"
expect_status 0 compare
contains "PASS numeric trace comparison: files=4"
contains "not structural/biological validation"
expect_status 0 compare --atol=0 --rtol=0 --all
expect_status 0 "$comparator" --help

"$writer" near "$candidate"
expect_status 0 compare --atol=2e-5 --rtol=2e-5
expect_status 1 compare --atol=2e-5 --rtol=0
contains "first_flat_index=1"
expect_status 1 compare --atol=0 --rtol=2e-5
contains "first_flat_index=0"
expect_status 1 compare --atol=0 --rtol=0

reset_fixtures
"$writer" diff "$candidate"
expect_status 1 compare
contains "file=\"$first\" reason=tolerance_mismatch first_flat_index=1"
contains "maxabs=1 mismatches=2"
# Maxabs covers the whole file, not only its first divergent element.
rm -- "$candidate/$second"
expect_status 1 compare
if grep -F "missing_in_candidate" "$log" > /dev/null; then
    echo "Did not stop at first lexicographically divergent file" >&2
    exit 1
fi
expect_status 1 compare --all
contains "divergent_files_reported=2"
contains "file=\"$second\" reason=missing_in_candidate"
first_failure=$(grep '^FAIL file=' "$log" | head -n 1)
[[ $first_failure == *"file=\"$first\""* ]]

reset_fixtures
rm -- "$candidate/$first"
expect_status 1 compare
contains "missing_in_candidate"
reset_fixtures
cp -- "$candidate/$first" "$candidate/0000_seed_6_00_extra_step_0000.f32"
expect_status 1 compare
contains "missing_in_reference"

for mode in nan inf negative_inf; do
    reset_fixtures
    "$writer" "$mode" "$candidate"
    expect_status 1 compare --atol=1e100 --rtol=1e100
    contains "reason=nonfinite_f32"
    contains "nonfinite_pairs=1"
    "$writer" "$mode" "$reference"
    expect_status 1 compare
    contains "reason=nonfinite_f32"
done
reset_fixtures
"$writer" nan "$reference"
expect_status 1 compare
contains "first_flat_index=1"

for mode in short long malformed malformed_integer empty_file; do
    reset_fixtures
    "$writer" "$mode" "$candidate"
    expect_status 1 compare
    case "$mode" in
        short|long) contains "reason=length_mismatch" ;;
        malformed*) contains "reason=malformed_size_not_multiple_of_4" ;;
        empty_file) contains "reason=empty_trace" ;;
    esac
done
reset_fixtures
"$writer" malformed "$reference"
expect_status 1 compare
contains "reason=malformed_size_not_multiple_of_4"
reset_fixtures
"$writer" empty_file "$reference"
"$writer" empty_file "$candidate"
expect_status 1 compare
contains "reason=empty_trace"

reset_fixtures
"$writer" integer "$candidate"
expect_status 1 compare --atol=1e100 --rtol=1e100
contains "file=\"$integers\" reason=integer_mismatch first_flat_index=1"
contains "reference=16909060 candidate=16909061 maxabs=1"
"$writer" integer_boundary "$candidate"
expect_status 1 compare
contains "reference=4294967295 candidate=4294967294 maxabs=1"
reset_fixtures
"$writer" late "$candidate"
expect_status 1 compare
contains "first_flat_index=16385"
contains "maxabs=4"
reset_fixtures
"$writer" signed_zero "$candidate"
expect_status 0 compare --atol=0 --rtol=0

reset_fixtures
"$writer" relative_reference "$reference"
"$writer" relative_candidate "$candidate"
expect_status 1 compare --atol=0 --rtol=0.5
expect_status 0 compare --atol=0 --rtol=1

reset_fixtures
rm -f -- "$reference/"*.f32 "$reference/"*.u32
expect_status 1 compare
contains "reason=empty_trace_directory"
reset_fixtures
rm -f -- "$candidate/"*.f32 "$candidate/"*.u32
expect_status 1 compare
contains "reason=empty_trace_directory"
rm -f -- "$reference/"*.f32 "$reference/"*.u32
expect_status 1 compare
contains "reason=empty_trace_directory"

reset_fixtures
expect_status 2 "$comparator"
expect_status 2 "$comparator" "--reference=$reference"
expect_status 2 "$comparator" --reference= "--candidate=$candidate"
expect_status 2 compare --unknown=value
expect_status 2 compare --all=yes
expect_status 2 compare --all --all
expect_status 2 compare "--reference=$reference"
expect_status 2 compare --atol=0 --atol=1
expect_status 2 compare --rtol=0 --rtol=1
expect_status 2 compare --atol 0
expect_status 2 compare --help
for flag in atol rtol; do
    for value in '' -1 nan NaN inf -inf 1e999 1e-999 ' 1' '1 ' 1garbage 0x1p0 . 1e+; do
        expect_status 2 compare "--$flag=$value"
    done
done
expect_status 0 compare --atol=+.0 --rtol=0E+0
expect_status 2 "$comparator" "--reference=$temp_root/nonexistent" "--candidate=$candidate"
expect_status 2 "$comparator" "--reference=$reference/$first" "--candidate=$candidate"
mkdir -- "$candidate/bad.f32"
expect_status 2 compare

printf 'PASS: native numeric trace comparator fixture test (%s CLI checks).\n' "$checks"
