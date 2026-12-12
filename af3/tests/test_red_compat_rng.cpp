// Added by Biomni.
// SPDX-License-Identifier: Apache-2.0
// Native C++ tests; no Python, JAX, PyTorch, NumPy, or framework linkage.
//
// The three fixed Threefry vectors are public Random123 test data, also
// reproduced in JAX random_test.py:204-225 (Copyright 2018 The JAX Authors).
// https://github.com/DEShawResearch/Random123-Boost/blob/65e3d874b67aa7b3e02d5ad8306462f52d2079c0/libs/random/test/test_threefry.cpp#L30-L32
// Reference queue semantics: Haiku base.py / stateful.py,
// Copyright 2019 DeepMind Technologies Limited. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Float references below are independent double std::erf bisection / analytic
// transforms, NOT old nonpartitionable random_test.py distribution vectors.
// Standalone:
// g++ -std=c++11 -O2 -Wall -Wextra -Werror -pedantic af3/tests/test_red_compat_rng.cpp -o /tmp/test_red_compat_rng
// /tmp/test_red_compat_rng

#include "../src/red_compat_rng.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

using af3compat::Key;
std::size_t checks = 0;
double maxInverseError = 0.0;
double maxNormalError = 0.0;
double maxGumbelError = 0.0;
double maxOrthogonalityError = 0.0;
double maxRotationError = 0.0;

void check(bool ok, const char* message) {
  ++checks;
  if (!ok) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(EXIT_FAILURE);
  }
}

bool equal(Key lhs, Key rhs) {
  return lhs.a == rhs.a && lhs.b == rhs.b;
}

void near(double actual, double expected, double tolerance, const char* message) {
  ++checks;
  if (!(std::abs(actual - expected) <= tolerance)) {
    std::cerr << std::setprecision(17) << "FAIL: " << message
              << " actual=" << actual << " expected=" << expected
              << " tolerance=" << tolerance << '\n';
    std::exit(EXIT_FAILURE);
  }
}

// Independently structured 20-round scalar reference; 64-bit intermediates
// make the modulo-2^32 additions explicit rather than depending on overflow.
Key referenceHash(Key key, uint32_t high, uint32_t low) {
  const uint32_t schedule[] = {key.a, key.b, key.a ^ key.b ^ 0x1bd11bdaU};
  const unsigned int rotation[] = {13, 15, 26, 6, 17, 29, 16, 24};
  uint32_t x = static_cast<uint32_t>(uint64_t(high) + schedule[0]);
  uint32_t y = static_cast<uint32_t>(uint64_t(low) + schedule[1]);
  for (unsigned int round = 0; round < 20; ++round) {
    x = static_cast<uint32_t>(uint64_t(x) + y);
    const unsigned int r = rotation[round % 8];
    const uint32_t rotated = static_cast<uint32_t>(
        (uint64_t(y) << r) | (uint64_t(y) >> (32U - r)));
    y = x ^ rotated;
    if (round % 4 == 3) {
      const unsigned int injection = (round + 1) / 4;
      x = static_cast<uint32_t>(uint64_t(x) + schedule[injection % 3]);
      y = static_cast<uint32_t>(
          uint64_t(y) + schedule[(injection + 1) % 3] + injection);
    }
  }
  return Key{x, y};
}

Key referenceSplit(Key key, uint64_t index) {
  return referenceHash(key, static_cast<uint32_t>(index >> 32),
                       static_cast<uint32_t>(index));
}

uint32_t referenceBits(Key key, uint64_t index) {
  const Key result = referenceSplit(key, index);
  return result.a ^ result.b;
}

// Algebraically independent of the production bitcast: exactly representable
// integer / 2^23. Volatile stores enforce the specified float32 operation order.
float referenceUniform(uint32_t word, float lo, float hi) {
  const float unit = static_cast<float>(word >> 9) / 8388608.0f;
  volatile float span = hi - lo;
  volatile float scaled = unit * span;
  volatile float shifted = scaled + lo;
  return std::max(lo, static_cast<float>(shifted));
}

double inverseErfByBisection(double target) {
  // This reference uses no approximation coefficients from the implementation.
  double lower = -8.0;
  double upper = 8.0;
  for (int i = 0; i < 96; ++i) {
    const double middle = (lower + upper) * 0.5;
    if (std::erf(middle) < target) lower = middle;
    else upper = middle;
  }
  return (lower + upper) * 0.5;
}

double referenceNormal(Key key, uint64_t index) {
  const float u = referenceUniform(
      referenceBits(key, index), std::nextafter(-1.0f, 0.0f), 1.0f);
  const float sqrtTwo = static_cast<float>(std::sqrt(2.0));
  return static_cast<double>(sqrtTwo) * inverseErfByBisection(u);
}

void testRandom123Vectors() {
  check(equal(af3compat::threefry(Key{0, 0}, 0, 0),
              Key{0x6b200159U, 0x99ba4efeU}),
        "Random123 all-zero vector");
  check(equal(af3compat::threefry(Key{0xffffffffU, 0xffffffffU},
                                0xffffffffU, 0xffffffffU),
              Key{0x1cb996fcU, 0xbb002be7U}),
        "Random123 all-ones vector");
  check(equal(af3compat::threefry(Key{0x13198a2eU, 0x03707344U},
                                0x243f6a88U, 0x85a308d3U),
              Key{0xc4923a9cU, 0x483df7a0U}),
        "Random123 asymmetric vector");
}

void testIntegerSemantics() {
  check(equal(af3compat::seedKey(0), Key{0, 0}), "seed zero");
  check(equal(af3compat::seedKey(42), Key{0, 42}), "seed low word");
  check(equal(af3compat::seedKey(UINT64_C(0x123456789abcdef0)),
              Key{0x12345678U, 0x9abcdef0U}), "seed high/low order");
  check(equal(af3compat::seedKey(UINT64_MAX), Key{UINT32_MAX, UINT32_MAX}),
        "seed all bits");
  check(equal(af3compat::split(Key{0, 0}, 0),
              Key{0x6b200159U, 0x99ba4efeU}), "partitionable split at zero");
  check(af3compat::bits(Key{0, 0}, 0) == (0x6b200159U ^ 0x99ba4efeU),
        "partitionable bits XOR both outputs");
  const uint64_t indices[] = {0, 1, 2, 3, 17, UINT32_MAX,
      UINT64_C(0x100000000), UINT64_C(0x100000001),
      UINT64_C(0xabcdef0123456789), UINT64_MAX};
  const Key keys[] = {Key{0, 0}, Key{0, 42}, Key{UINT32_MAX, UINT32_MAX},
                      Key{0x12345678U, 0x9abcdef0U}};
  for (Key key : keys) {
    for (uint64_t i : indices) {
      check(equal(af3compat::split(key, i), referenceSplit(key, i)),
            "split agrees with independently structured counter hash");
      check(af3compat::bits(key, i) == referenceBits(key, i),
            "bits high/low counter semantics");
      check(equal(af3compat::split(key, i), af3compat::split(key, i)),
            "split deterministic");
      const uint32_t data = static_cast<uint32_t>(i);
      check(equal(af3compat::foldIn(key, data), referenceHash(key, 0, data)),
            "foldIn counter is (0,data)");
      check(equal(af3compat::foldIn(key, data), af3compat::split(key, data)),
            "split/fold symmetry for uint32 data");
    }
    check(!equal(af3compat::split(key, UINT64_C(0x100000000)),
                 af3compat::foldIn(key, 0)),
          "split preserves high index word rather than truncating");
  }
}

void testShapeFlatIndices() {
  const Key key = af3compat::seedKey(819);
  std::array<uint32_t, 30> flat;
  std::array<float, 30> normals;
  std::array<float, 30> gumbels;
  for (std::size_t i = 0; i < flat.size(); ++i) {
    flat[i] = af3compat::bits(key, i);
    normals[i] = af3compat::normal(key, i);
    gumbels[i] = af3compat::gumbel(key, i);
  }
  const std::size_t shapes[][3] = {{2, 3, 5}, {5, 2, 3}, {1, 30, 1}};
  for (const auto& shape : shapes) {
    for (std::size_t a = 0; a < shape[0]; ++a) {
      for (std::size_t b = 0; b < shape[1]; ++b) {
        for (std::size_t c = 0; c < shape[2]; ++c) {
          const std::size_t index = (a * shape[1] + b) * shape[2] + c;
          check(flat[index] == referenceBits(key, index), "row-major bits");
          check(normals[index] == af3compat::normal(key, index),
                "normal shape-flat invariance");
          check(gumbels[index] == af3compat::gumbel(key, index),
                "gumbel shape-flat invariance");
          check(equal(af3compat::split(key, index), referenceSplit(key, index)),
                "split shape-flat invariance");
        }
      }
    }
  }
  for (std::size_t i = 0; i < 17; ++i) {
    check(flat[i] == af3compat::bits(key, i), "odd length prefix invariance");
  }
}

void testFloatTransforms() {
  const float lo = std::nextafter(-1.0f, 0.0f);
  const float tiny = std::numeric_limits<float>::min();
  check(af3compat::detail::uniformFromBits(0, lo, 1) == lo,
        "normal uniform lower endpoint is nextafter(-1,0)");
  check(af3compat::detail::uniformFromBits(UINT32_MAX, lo, 1) < 1.0f,
        "normal uniform excludes one");
  check(af3compat::detail::uniformFromBits(0, tiny, 1) == tiny,
        "gumbel uniform lower endpoint is FLT_MIN");
  check(af3compat::detail::uniformFromBits(UINT32_MAX, tiny, 1) < 1.0f,
        "gumbel uniform excludes one");
  for (uint32_t word : {0U, 1U, 511U, 512U, 0x7fffffffU,
                        0x80000000U, 0xfffffe00U, UINT32_MAX}) {
    for (float lower : {lo, tiny}) {
      check(af3compat::detail::uniformFromBits(word, lower, 1) ==
                referenceUniform(word, lower, 1),
            "uniform bit construction and float32 scaling");
    }
  }
  check(std::isinf(af3compat::detail::inverseErf32(1)) &&
            af3compat::detail::inverseErf32(1) > 0,
        "inverse-erf positive infinity endpoint");
  check(std::isinf(af3compat::detail::inverseErf32(-1)) &&
            af3compat::detail::inverseErf32(-1) < 0,
        "inverse-erf negative infinity endpoint");
  check(std::isnan(af3compat::detail::inverseErf32(1.01f)),
        "inverse-erf out of domain is NaN");
  check(std::isnan(af3compat::detail::inverseErf32(
            std::numeric_limits<float>::quiet_NaN())),
        "inverse-erf propagates NaN");
  check(std::signbit(af3compat::detail::inverseErf32(-0.0f)),
        "inverse-erf preserves negative zero");
  const float special[] = {lo, -0.9999f, -0.997f, -0.99f, -0.5f, 0.0f,
                           0.5f, 0.99f, 0.997f, 0.9999f, -lo};
  // XLA first rounds x*x to float32. Its error is amplified by log1p near
  // the tails: this is intentionally not an exact double-precision erfinv.
  // Check both an absolute inverse tolerance and a tighter erf round trip.
  for (float x : special) {
    const double actual = af3compat::detail::inverseErf32(x);
    const double expected = inverseErfByBisection(x);
    maxInverseError = std::max(maxInverseError, std::abs(actual - expected));
    near(actual, expected, 2.0e-5, "inverse-erf tail and branch checks");
  }
  for (int i = 0; i <= 10000; ++i) {
    const float x = static_cast<float>(-0.9999 + 1.9998 * (i / 10000.0));
    const double actual = af3compat::detail::inverseErf32(x);
    const double expected = inverseErfByBisection(x);
    maxInverseError = std::max(maxInverseError, std::abs(actual - expected));
    near(actual, expected, 2.0e-5, "inverse-erf vs independent std::erf root");
    near(std::erf(actual), x, 3.0e-7, "inverse-erf round trip");
  }
  const Key key = af3compat::seedKey(UINT64_C(0x123456789abcdef0));
  for (uint64_t i = 0; i < 12000; ++i) {
    const float n = af3compat::normal(key, i);
    const double expectedNormal = referenceNormal(key, i);
    maxNormalError = std::max(maxNormalError, std::abs(n - expectedNormal));
    check(std::isfinite(n), "finite normal");
    near(n, expectedNormal, 3.0e-5, "normal vs analytic inverse-erf reference");
    const float g = af3compat::gumbel(key, i);
    const float u = referenceUniform(referenceBits(key, i), tiny, 1.0f);
    const double expectedGumbel = -std::log(-std::log(static_cast<double>(u)));
    maxGumbelError = std::max(maxGumbelError, std::abs(g - expectedGumbel));
    check(std::isfinite(g), "finite low-mode gumbel");
    near(g, expectedGumbel, 1.5e-6, "gumbel vs analytic nested-log reference");
  }
}

// Independently simulate Haiku 0.0.16's reserve-size-one PRNGSequence queue.
// No production split/hash/schedule helper is used by this simulator.
struct ReferenceSequence {
  Key root;
  Key pending;
  bool hasPending;
  uint64_t producedKeys;
  uint64_t consumedKeys;
  explicit ReferenceSequence(uint32_t seed)
      : root{0, seed}, pending{0, 0}, hasPending(false),
        producedKeys(0), consumedKeys(0) {}
  void reserve() {
    if (!hasPending) {
      pending = referenceSplit(root, 1);
      root = referenceSplit(root, 0);
      hasPending = true;
      ++producedKeys;
    }
  }
  Key next() {
    reserve();
    hasPending = false;
    ++consumedKeys;
    return pending;
  }
};

void testEmptyTrunkAndMsaSchedules() {
  for (uint32_t seed : {0U, 1U, 42U, UINT32_MAX}) {
    ReferenceSequence managed(seed);
    check(equal(af3compat::modelKey(seed), managed.next()), "model key schedule");
    Key recycleRoot = af3compat::modelKey(seed);
    managed.reserve();  // fori_loop before entry.
    for (int pass = 0; pass < 8; ++pass) {
      const Key recycle = referenceSplit(recycleRoot, 1);
      recycleRoot = referenceSplit(recycleRoot, 0);
      const Key templateRetained = referenceSplit(recycle, 0);
      const Key sampleKey = referenceSplit(templateRetained, 1);
      check(equal(af3compat::msaKey(seed, pass), sampleKey),
            "zero-based recycle/template/shuffle schedule");
      managed.reserve();  // no managed key consumed by this simulated body.
    }
    check(equal(af3compat::diffusionKey(seed), managed.next()),
          "EMPTY-TRUNK-ONLY: reservation does not skip pending diffusion key");
    ReferenceSequence withConsumer(seed);
    (void)withConsumer.next();
    withConsumer.reserve();
    (void)withConsumer.next();  // A hypothetical managed consumer in loop body.
    withConsumer.reserve();
    check(!equal(af3compat::diffusionKey(seed), withConsumer.next()),
          "managed consumer invalidates EMPTY-TRUNK-ONLY diffusion helper");
    const Key msa = af3compat::msaKey(seed, 0);
    for (uint32_t row = 0; row < 16; ++row) {
      const Key perRow = referenceHash(msa, 0, row);
      check(af3compat::gumbel(af3compat::foldIn(msa, row), 0) ==
                af3compat::gumbel(perRow, 0),
            "MSA padding-consistent row key folds row then samples scalar");
    }
  }
  bool rejected = false;
  try {
    (void)af3compat::msaKey(42, -1);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  check(rejected, "negative MSA pass rejected");
}

// Independent direct formula, with no queue or production hash/split calls.
Key referenceManagedRoot(uint32_t seed, uint64_t advances) {
  Key root{0, seed};
  while (advances != 0) {
    root = referenceHash(root, 0, 0);
    --advances;
  }
  return root;
}

// consumedBefore is the zero-based index of the desired managed key.
Key referenceManagedKey(uint32_t seed, uint64_t consumedBefore) {
  return referenceHash(referenceManagedRoot(seed, consumedBefore), 0, 1);
}

void referenceLayerStack(ReferenceSequence& managed) {
  // layer_stack.py: __call__'s maybe_next_rng_key, then _get_rng_stack.
  // lift.py's apply branch is a params/state lookup with NO extra RNG.
  (void)managed.next();
  (void)managed.next();
}

void testStackEnabledDiffusionSchedules() {
  // Repeated seeds are deliberate: calls must not retain mutable RNG state.
  const uint32_t seeds[] = {0U, 1U, 42U, UINT32_MAX, 42U, 0U};
  for (uint32_t seed : seeds) {
    for (int passes : {1, 2, 11}) {
      for (int slots : {0, 1, 4}) {
        ReferenceSequence managed(seed);
        check(equal(managed.next(), af3compat::modelKey(seed)),
              "stack-enabled model consumes the first managed key");
        managed.reserve();  // hk.fori_loop boundary, before any bodies.
        for (int pass = 0; pass < passes; ++pass) {
          check(managed.hasPending, "fori body starts with a prefetched key");
          managed.reserve();  // hk.scan boundary, also for zero templates.
          for (int slot = 0; slot < slots; ++slot) {
            referenceLayerStack(managed);  // Both calls for this template.
            managed.reserve();  // End of EACH template scan body.
            check(managed.hasPending &&
                      managed.producedKeys == managed.consumedKeys + 1,
                  "template scan prefetch advances root but not consumption");
          }
          // Both stacks occur AFTER the template scan, using the same queue.
          referenceLayerStack(managed);  // MSA: __call__ + _get_rng_stack.
          referenceLayerStack(managed);  // Pairformer: both calls as well.
          managed.reserve();  // End of EACH fori_loop body.
          const uint64_t expected = UINT64_C(1) +
              static_cast<uint64_t>(pass + 1) *
                  (UINT64_C(2) * static_cast<uint64_t>(slots) + UINT64_C(4));
          check(managed.consumedKeys == expected,
                "model plus all template/MSA/pairformer consumers counted");
          check(managed.hasPending && managed.producedKeys == expected + 1,
                "fori prefetch leaves the physical root one key ahead");
          check(equal(managed.root,
                      referenceManagedRoot(seed, expected + 1)),
                "physical root matches consumed keys plus one prefetch");
          check(equal(managed.pending, referenceManagedKey(seed, expected)),
                "prefetched next key equals logical consumed-key formula");
        }
        const uint64_t priorKeys = UINT64_C(1) +
            static_cast<uint64_t>(passes) *
                (UINT64_C(2) * static_cast<uint64_t>(slots) + UINT64_C(4));
        const Key expected = referenceManagedKey(seed, priorKeys);
        const Key actual = af3compat::diffusionKey(seed, passes, slots);
        check(equal(actual, managed.next()),
              "diffusion key equals independent fori/scan queue simulation");
        check(equal(actual, expected),
              "diffusion key equals independent consumed-key formula");
        check(equal(actual, af3compat::diffusionKey(seed, passes, slots)),
              "stack-enabled diffusion key is deterministic");
        check(!equal(actual, af3compat::diffusionKey(seed)),
              "ordinary stack-enabled diffusion invalidates empty-trunk key");
        check(managed.consumedKeys == priorKeys + 1 && !managed.hasPending,
              "diffusion consumes exactly the key prefetched at body end");
      }
    }
  }

  // Exact fixtures generated by a separate standalone scalar C++ Threefry
  // reference, not by this header and not by a Python/JAX runtime.
  struct Fixture {
    uint32_t seed;
    int passes;
    int slots;
    Key expected;
  };
  const Fixture fixtures[] = {
      {0U, 1, 4, Key{0x4d927317U, 0x4b47b665U}},
      {1U, 2, 1, Key{0xe99e4d10U, 0x70269e7fU}},
      {42U, 11, 4, Key{0xf3f58882U, 0xf8949eb9U}},
      {UINT32_MAX, 11, 4, Key{0xc795f3c9U, 0x714aeef5U}},
      {42U, 1, 0, Key{0x863f6674U, 0x13c7911aU}},
      {42U, 2, 4, Key{0x2b7181a5U, 0x91aadf99U}},
  };
  for (const Fixture& f : fixtures) {
    check(equal(af3compat::diffusionKey(f.seed, f.passes, f.slots), f.expected),
          "stack-enabled diffusion hardcoded exact fixture");
  }
  const int invalid[][2] = {{0, 4}, {-1, 4}, {1, -1}};
  for (const auto& args : invalid) {
    bool rejected = false;
    try {
      (void)af3compat::diffusionKey(42, args[0], args[1]);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    check(rejected, "nonpositive passes or negative template slots rejected");
  }
}

void testAugmentations() {
  for (uint32_t seed = 0; seed < 1024; ++seed) {
    const Key key = af3compat::split(af3compat::seedKey(seed), seed);
    float storage[14];
    storage[0] = 123.0f;
    storage[13] = -456.0f;
    float* result = storage + 1;
    af3compat::augmentation(key, result);
    float repeat[12];
    af3compat::augmentation(key, repeat);
    check(storage[0] == 123.0f && storage[13] == -456.0f,
          "augmentation writes exactly twelve floats");
    for (int i = 0; i < 12; ++i) {
      check(std::isfinite(result[i]), "finite augmentation component");
      check(result[i] == repeat[i], "deterministic augmentation");
    }
    const Key rotationKey = referenceSplit(key, 0);
    const Key translationKey = referenceSplit(key, 1);
    double reference[9];
    for (int i = 0; i < 6; ++i) reference[i] = referenceNormal(rotationKey, i);
    double norm = std::sqrt(reference[0] * reference[0] +
                            reference[1] * reference[1] +
                            reference[2] * reference[2]);
    for (int i = 0; i < 3; ++i) reference[i] /= std::max(1.0e-10, norm);
    const double dot = reference[0] * reference[3] +
                       reference[1] * reference[4] +
                       reference[2] * reference[5];
    for (int i = 0; i < 3; ++i) reference[i + 3] -= reference[i] * dot;
    norm = std::sqrt(reference[3] * reference[3] +
                     reference[4] * reference[4] +
                     reference[5] * reference[5]);
    for (int i = 3; i < 6; ++i) reference[i] /= std::max(1.0e-10, norm);
    reference[6] = reference[1] * reference[5] - reference[2] * reference[4];
    reference[7] = reference[2] * reference[3] - reference[0] * reference[5];
    reference[8] = reference[0] * reference[4] - reference[1] * reference[3];
    for (int i = 0; i < 9; ++i) {
      maxRotationError = std::max(maxRotationError,
                                  std::abs(result[i] - reference[i]));
      near(result[i], reference[i], 3.0e-5, "row-major Gram-Schmidt reference");
    }
    for (int i = 0; i < 3; ++i) {
      check(result[9 + i] == af3compat::normal(translationKey, i),
            "translation comes from independent split index one");
      near(result[9 + i], referenceNormal(translationKey, i), 3.0e-5,
           "translation normal analytic check");
      for (int j = 0; j < 3; ++j) {
        double rows = 0.0;
        double columns = 0.0;
        for (int k = 0; k < 3; ++k) {
          rows += double(result[i * 3 + k]) * result[j * 3 + k];
          columns += double(result[k * 3 + i]) * result[k * 3 + j];
        }
        const double expected = i == j ? 1.0 : 0.0;
        maxOrthogonalityError = std::max(maxOrthogonalityError,
                                         std::abs(rows - expected));
        maxOrthogonalityError = std::max(maxOrthogonalityError,
                                         std::abs(columns - expected));
        near(rows, expected, 2.0e-5, "rotation R R^T identity");
        near(columns, expected, 2.0e-5, "rotation R^T R identity");
      }
    }
    const double det =
        double(result[0]) * (double(result[4]) * result[8] -
                             double(result[5]) * result[7]) -
        double(result[1]) * (double(result[3]) * result[8] -
                             double(result[5]) * result[6]) +
        double(result[2]) * (double(result[3]) * result[7] -
                             double(result[4]) * result[6]);
    near(det, 1.0, 2.0e-5, "proper rotation determinant positive one");
  }
}

}  // namespace

int main() {
  testRandom123Vectors();
  testIntegerSemantics();
  testShapeFlatIndices();
  testFloatTransforms();
  testEmptyTrunkAndMsaSchedules();
  testStackEnabledDiffusionSchedules();
  testAugmentations();
  std::cout << "PASS: " << checks << " checks; all 3 Random123 vectors exact\n"
            << "54 stack-enabled schedule cases; 6 exact C++ fixtures\n"
            << std::setprecision(9)
            << "max inverse-erf absolute error: " << maxInverseError << '\n'
            << "max normal absolute error: " << maxNormalError << '\n'
            << "max gumbel absolute error: " << maxGumbelError << '\n'
            << "max rotation reference error: " << maxRotationError << '\n'
            << "max rotation orthogonality error: "
            << maxOrthogonalityError << '\n';
  return EXIT_SUCCESS;
}
