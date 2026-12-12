// Added by Biomni. SPDX-License-Identifier: Apache-2.0
// Standalone host tests. No framework or accelerator execution.
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic af3/tests/test_red_compat_msa.cpp -o /tmp/test_red_compat_msa
#include "../src/red_compat_msa.h"
#include "../src/red_compat_trace.h"
#include <array>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {
int checks = 0;
void check(bool condition, const char* label) {
  ++checks;
  if (!condition) { std::cerr << "FAIL: " << label << '\n'; std::exit(1); }
}
template <class F> void rejects(F f, const char* label) {
  bool rejected = false;
  try { f(); } catch (const std::exception&) { rejected = true; }
  check(rejected, label);
}

// Independent scalar mathematical oracle. Does not call production key,
// distribution or sorting functions. Threefry modulo arithmetic is explicit
// in uint64 instead of depending on overflow. Reference Random123 round
// constants are also pinned in the separate RNG known-answer tests.
using Pair = std::array<uint32_t, 2>;
Pair hash(Pair key, uint32_t index) {
  const uint32_t ks[3] = {key[0], key[1], key[0] ^ key[1] ^ 0x1bd11bdaU};
  const unsigned int rotations[8] = {13, 15, 26, 6, 17, 29, 16, 24};
  uint32_t x = ks[0];
  uint32_t y = static_cast<uint32_t>(uint64_t(ks[1]) + index);
  for (unsigned int block = 0; block < 5; ++block) {
    for (unsigned int j = 0; j < 4; ++j) {
      const unsigned int r = rotations[(4 * block + j) % 8];
      x = static_cast<uint32_t>(uint64_t(x) + y);
      const uint32_t rotated = static_cast<uint32_t>((uint64_t(y) << r) |
                                                    (uint64_t(y) >> (32 - r)));
      y = rotated ^ x;
    }
    const unsigned int s = block + 1;
    x = static_cast<uint32_t>(uint64_t(x) + ks[s % 3]);
    y = static_cast<uint32_t>(uint64_t(y) + ks[(s + 1) % 3] + s);
  }
  return Pair{x, y};
}

std::vector<int> oracle(uint32_t seed, int pass, const std::vector<float>& mask,
                         int rows, int cols, int count) {
  Pair root = hash(Pair{0, seed}, 1);  // first managed model key
  for (int i = 0; i < pass; ++i) root = hash(root, 0);
  const Pair recycle = hash(root, 1);
  const Pair msa = hash(hash(recycle, 0), 1);  // template retain; shuffle sample
  std::vector<std::pair<float, int>> scored;
  for (int r = 0; r < rows; ++r) {
    const Pair bits = hash(hash(msa, static_cast<uint32_t>(r)), 0);
    const uint32_t word = bits[0] ^ bits[1];
    // Integer scaling is algebraically independent of production's bitcast.
    const float u = static_cast<float>(word >> 9) / 8388608.0f;
    const float tiny = std::numeric_limits<float>::min();
    volatile float span = 1.0f - tiny;
    volatile float scale = u * span;
    volatile float uniform = scale + tiny;
    const float firstLog = static_cast<float>(std::log(static_cast<double>(uniform)));
    const float g = static_cast<float>(-std::log(-static_cast<double>(firstLog)));
    float sum = 0;
    for (int c = 0; c < cols; ++c) sum += mask[static_cast<size_t>(r) * cols + c];
    const float logit = (std::min(1.0f, std::max(0.0f, sum)) - 1.0f) * 1000000.0f;
    volatile float score = logit + g;
    scored.push_back({score, r});
  }
  // Independent quadratic selection; no production comparator/std::sort.
  std::vector<int> selected;
  while (!scored.empty() && static_cast<int>(selected.size()) < count) {
    size_t best = 0;
    for (size_t i = 1; i < scored.size(); ++i)
      if (scored[i].first > scored[best].first ||
          (scored[i].first == scored[best].first && scored[i].second > scored[best].second))
        best = i;
    selected.push_back(scored[best].second);
    scored.erase(scored.begin() + static_cast<std::ptrdiff_t>(best));
  }
  return selected;
}

const std::vector<float> mask = {
    1,1,1,1, 0,0,0,0, 0,1,0,0, 1,0,1,0,
    0,0,0,0, 0,0,1,0, 0,0,0,0, 0,0,0,0,
    1,0,0,0, 0,0,0,0, 1,1,1,1, 0,0,0,0};

std::vector<int> select(uint32_t seed, int pass, const std::vector<float>& m,
                         int rows, int cols, int count) {
  return af3compat::msaSelectRows(seed, pass, rows, count, cols,
      [&](int r, int c) { return m[static_cast<size_t>(r) * cols + c]; });
}

void testMsa() {
  // Frozen values below are emitted by the independent scalar oracle, not
  // copied from production output. All selected active scores are distinct.
  const std::vector<int> frozen0 = {0, 2, 3, 5, 8, 10};
  const std::vector<int> frozen1 = {5, 8, 10, 0, 3, 2};
  check(select(42, 0, mask, 12, 4, 6) == frozen0, "frozen padded pool pass zero");
  check(select(42, 1, mask, 12, 4, 6) == frozen1, "frozen padded pool pass one");
  for (uint32_t seed : {0U, 1U, 42U, UINT32_MAX})
    for (int pass : {0, 1, 2, 10})
      check(select(seed, pass, mask, 12, 4, 12) == oracle(seed, pass, mask, 12, 4, 12),
            "all actual/padded rows agree with independent oracle");
  check(select(42, 0, mask, 12, 4, 0).empty(), "zero retained rows");
  check(select(42, 0, {}, 0, 4, 4).empty(), "empty pool");
  check(select(42, 0, mask, 12, 4, 99).size() == 12, "count clipped to pool");
  std::vector<float> live(6, 1.0f), padded = live;
  padded.resize(24, 0.0f);
  check(select(42, 0, live, 6, 1, 6) != std::vector<int>({0,1,2,3,4,5}),
        "shallow P equals S is still permuted");
  check(select(42, 0, live, 6, 1, 6) == select(42, 0, padded, 24, 1, 6),
        "appended masked padding leaves live row permutation unchanged");
  live[0] = 0;  // no forced query row, even when requesting fewer rows
  const auto noQuery = select(42, 0, live, 6, 1, 3);
  check(std::find(noQuery.begin(), noQuery.end(), 0) == noQuery.end(), "query not forcibly retained");
  live[0] = 1;
  const auto scores6 = af3compat::msaScores(42, 0, 6, 1, [&](int r, int) { return live[r]; });
  const auto scores24 = af3compat::msaScores(42, 0, 24, 1, [&](int r, int) { return padded[r]; });
  check(std::equal(scores6.begin(), scores6.end(), scores24.begin()), "padding-consistent scalar keys");
  check(af3compat::msaOrder({1,1,1,1}, 4) == std::vector<int>({3,2,1,0}),
        "documented deterministic descending-index ties");
  std::vector<float> extended = mask;
  extended.insert(extended.end(), {1,1,1,1, 0,0,0,0});  // active plus zero synthetic padding
  check(select(42, 0, extended, 14, 4, 8) == oracle(42, 0, extended, 14, 4, 8),
        "synthetic padded pool may contain active and zero rows");
  check(select(42, 0, {1,0,0,1,0,1}, 3, 2, 3) ==
        select(42, 0, {1,0,0,0,1,0,0,1,0}, 3, 3, 3), "masked column padding");
  const std::vector<float> fractions = {0, 0.25f, 1, 2};
  const auto fractional = af3compat::msaScores(42, 0, 4, 1,
      [&](int r, int) { return fractions[r]; });
  check(fractional[0] < -999980 && fractional[1] > -750020 &&
        fractional[1] < -749980 && fractional[2] > -20 && fractional[3] > -20,
        "row mask sum is clipped before logit penalty");
  rejects([&] { select(42, -1, mask, 12, 4, 4); }, "negative pass rejected");
  rejects([&] { select(42, 0, mask, -1, 4, 4); }, "negative shape rejected");
  rejects([&] { select(42, 0, mask, 12, 4, -1); }, "negative count rejected");
  rejects([&] { af3compat::msaOrder({std::numeric_limits<float>::quiet_NaN()}, 1); },
          "NaN score rejected");
  // Native packed mask extraction matches the float-mask path.
  std::vector<uint32_t> packed(mask.size());
  for (size_t i = 0; i < packed.size(); ++i)
    packed[i] = 21U | (7U << 8) | (static_cast<uint32_t>(mask[i]) << 16);
  check(select(42, 0, mask, 12, 4, 8) == af3compat::msaSelectRows(42, 0, 12, 8, 4,
      [&](int r, int c) { return static_cast<float>((packed[r * 4 + c] >> 16) & 1U); }),
      "packed and unpacked input masks agree");
}

std::vector<unsigned char> bytes(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  return std::vector<unsigned char>(std::istreambuf_iterator<char>(file), {});
}

void testTrace() {
  char pattern[] = "/tmp/af3_trace_msa_XXXXXX";
  char* created = ::mkdtemp(pattern);
  check(created != nullptr, "temporary trace directory");
  const std::filesystem::path dir(created);
  const std::string nested = (dir / "nested").string();
  af3compat::Trace trace(nested, UINT64_C(18446744073709551615), 3);
  const uint32_t words[] = {0x01020304U, 0U, UINT32_MAX};
  trace.words("01_msa", 0, words, 3);
  const auto path = std::filesystem::path(nested) /
      "0003_seed_18446744073709551615_01_msa_step_0000.u32";
  check(bytes(path) == std::vector<unsigned char>({4,3,2,1,0,0,0,0,255,255,255,255}),
        "little-endian u32 and exact filename");
  rejects([&] { trace.words("01_msa", 0, words, 3); }, "trace never overwrites");
  check(bytes(path)[0] == 4 && bytes(path).size() == 12, "duplicate leaves original intact");
  af3compat::Trace(nested, UINT64_MAX, 4).words("01_msa", 0, words, 3);
  check(std::filesystem::exists(std::filesystem::path(nested) /
      "0004_seed_18446744073709551615_01_msa_step_0000.u32"), "group separates duplicate seeds");
  const float floats[] = {1, -2, -0.0f, std::numeric_limits<float>::infinity()};
  trace.floats("02_coordinates", -1, floats, 4);
  check(bytes(std::filesystem::path(nested) /
      "0003_seed_18446744073709551615_02_coordinates_step_-001.f32") ==
        std::vector<unsigned char>({0,0,128,63,0,0,0,192,0,0,0,128,0,0,128,127}),
        "little-endian float32 preserves signed zero and infinity");
  std::vector<uint32_t> big(2051, 0x12345678U);
  trace.words("03_chunk", 8, big.data(), big.size());
  const auto payload = bytes(std::filesystem::path(nested) /
      "0003_seed_18446744073709551615_03_chunk_step_0008.u32");
  check(payload.size() == big.size() * 4 && payload[4096] == 0x78 &&
        payload.back() == 0x12, "trace chunk boundaries");
  trace.words("04_empty", 0, nullptr, 0);
  rejects([&] { trace.words("../escape", 0, words, 3); }, "path traversal rejected");
  rejects([&] { trace.words("msa", 0, words, 3); }, "stage requires numeric prefix");
  rejects([&] { trace.words("05_null", 0, nullptr, 1); }, "null payload rejected");
  af3compat::Trace("", 0, 0).words(nullptr, 0, nullptr, 4);
  check(!std::filesystem::exists(dir / "unexpected"), "disabled trace has no output");
  std::filesystem::remove_all(dir);
}
}  // namespace

int main(int argc, char**) {
  if (argc > 1) {
    for (int pass : {0, 1}) {
      for (int row : oracle(42, pass, mask, 12, 4, 6)) std::cout << row << ',';
      std::cout << '\n';
    }
    return 0;
  }
  testMsa();
  testTrace();
  std::cout << "PASS: " << checks << " native MSA/trace checks\n";
}
