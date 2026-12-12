// Added by Biomni.
// SPDX-License-Identifier: Apache-2.0
// Standalone Threefry PRNG and float32 sampling; no framework dependency.
//
// Portions adapted from:
// Copyright 2021 The JAX Authors. (jax/_src/prng.py)
// Copyright 2018 The JAX Authors. (jax/_src/random.py)
// Copyright 2018 The OpenXLA Authors. (xla/hlo/builder/lib/math.cc)
// Copyright 2019 DeepMind Technologies Limited. All Rights Reserved.
// (Haiku base.py / stateful.py PRNG reservation semantics)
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
// Algorithm references (the downloaded sources are the specification):
//   JAX v0.9.1: https://github.com/jax-ml/jax/blob/jax-v0.9.1/jax/_src/prng.py
//   JAX v0.9.1: https://github.com/jax-ml/jax/blob/jax-v0.9.1/jax/_src/random.py
//   OpenXLA pinned by JAX v0.9.1 (ErfInv32 checked against this revision):
//   https://github.com/openxla/xla/blob/3cc8846c10052cc1c32c4db87866eac4e4cdbccd/xla/hlo/builder/lib/math.cc
//   Haiku v0.0.16: https://github.com/google-deepmind/dm-haiku/blob/v0.0.16/haiku/_src/base.py
//   Haiku v0.0.16: https://github.com/google-deepmind/dm-haiku/blob/v0.0.16/haiku/_src/stateful.py
//   Haiku v0.0.16: https://github.com/google-deepmind/dm-haiku/blob/v0.0.16/haiku/_src/layer_stack.py
//   Haiku v0.0.16: https://github.com/google-deepmind/dm-haiku/blob/v0.0.16/haiku/_src/lift.py
//   ErfInv32 uses M. Giles, "Approximating the erfinv function", as in XLA.
//   Threefry2x32-20: Salmon et al., "Parallel Random Numbers: As Easy as 1, 2, 3".
//
// Contract: JAX threefry_partitionable=true, float32 normal, low-mode gumbel.
// Indices are *global row-major flat indices*, not independent split subkeys.
// Integer outputs are exact. Transcendentals/reductions are not promised
// bit-identical across XLA backends; compare floats with an appropriate tolerance.
// This independently written augmentation returns only rotation/translation:
// centering, coordinate multiplication, masking, and sampler state are the caller's
// responsibility. Its ordering follows original AF3 diffusion_head.py, whose
// source is Copyright 2024 DeepMind Technologies Limited, CC BY-NC-SA 4.0:
// https://creativecommons.org/licenses/by-nc-sa/4.0/

#ifndef AF3_RED_COMPAT_RNG_H_
#define AF3_RED_COMPAT_RNG_H_

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define AF3COMPAT_RNG_HD __host__ __device__
#else
#define AF3COMPAT_RNG_HD
#endif

namespace af3compat {

struct Key {
  uint32_t a, b;
};

static_assert(sizeof(float) == sizeof(uint32_t) &&
                  std::numeric_limits<float>::is_iec559 &&
                  std::numeric_limits<float>::digits == 24,
              "af3compat requires IEEE-754 binary32");

namespace detail {

// Explicit rounding prevents --use_fast_math from selecting approximate
// reciprocal/rsqrt or contracting float32 arithmetic into an FMA. Volatile
// temporaries provide the corresponding operation boundaries on the host.
AF3COMPAT_RNG_HD inline float add(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fadd_rn(a, b);
#else
  volatile float r = a + b;
  return r;
#endif
}

AF3COMPAT_RNG_HD inline float sub(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fsub_rn(a, b);
#else
  volatile float r = a - b;
  return r;
#endif
}

AF3COMPAT_RNG_HD inline float mul(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fmul_rn(a, b);
#else
  volatile float r = a * b;
  return r;
#endif
}

AF3COMPAT_RNG_HD inline float divide(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fdiv_rn(a, b);
#else
  volatile float r = a / b;
  return r;
#endif
}

AF3COMPAT_RNG_HD inline float squareRoot(float a) {
#if defined(__CUDA_ARCH__)
  return __fsqrt_rn(a);
#else
  return std::sqrt(a);
#endif
}

AF3COMPAT_RNG_HD inline float logarithm(float a) {
#if defined(__CUDA_ARCH__)
  // --use_fast_math rewrites logf to the approximate __logf intrinsic.
  // Double libdevice log + explicit binary32 rounding avoids that rewrite.
  return __double2float_rn(::log(static_cast<double>(a)));
#else
  return std::log(a);
#endif
}

AF3COMPAT_RNG_HD inline float logOnePlus(float a) {
#if defined(__CUDA_ARCH__)
  return __double2float_rn(::log1p(static_cast<double>(a)));
#else
  return std::log1p(a);
#endif
}

AF3COMPAT_RNG_HD inline float floatFromBits(uint32_t word) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(word);
#else
  float result;
  std::memcpy(&result, &word, sizeof(result));
  return result;
#endif
}

AF3COMPAT_RNG_HD inline uint32_t rotateLeft(uint32_t x, unsigned int n) {
  return (x << n) | (x >> (32U - n));
}

AF3COMPAT_RNG_HD inline float maximum(float a, float b) {
  return a < b ? b : a;
}

// JAX _uniform: set exponent to 1, use the top 23 bits as mantissa, subtract 1,
// scale to [lo, hi), then clamp to lo. The scaling uses float32 throughout.
AF3COMPAT_RNG_HD inline float uniformFromBits(uint32_t word, float lo, float hi) {
  const float u = sub(floatFromBits(0x3f800000U | (word >> 9)), 1.0f);
  return maximum(lo, add(mul(u, sub(hi, lo)), lo));
}

// Adapted from OpenXLA ErfInv32; retain its log1p(-x*x), branch point, and
// all eighteen float32 coefficients. Out-of-domain inputs propagate NaN.
AF3COMPAT_RNG_HD inline float inverseErf32(float x) {
  if (x == 1.0f) return floatFromBits(0x7f800000U);
  if (x == -1.0f) return floatFromBits(0xff800000U);
  float w = -logOnePlus(-mul(x, x));
  const bool small = w < 5.0f;
  const float low[9] = {
      2.81022636e-08f, 3.43273939e-07f, -3.5233877e-06f,
      -4.39150654e-06f, 0.00021858087f, -0.00125372503f,
      -0.00417768164f, 0.246640727f, 1.50140941f};
  const float high[9] = {
      -0.000200214257f, 0.000100950558f, 0.00134934322f,
      -0.00367342844f, 0.00573950773f, -0.0076224613f,
      0.00943887047f, 1.00167406f, 2.83297682f};
  w = small ? sub(w, 2.5f) : sub(squareRoot(w), 3.0f);
  float p = small ? low[0] : high[0];
  for (int i = 1; i < 9; ++i) {
    p = add(small ? low[i] : high[i], mul(p, w));
  }
  return mul(p, x);
}

AF3COMPAT_RNG_HD inline float dot3(const float* a, const float* b) {
  return add(add(mul(a[0], b[0]), mul(a[1], b[1])), mul(a[2], b[2]));
}

}  // namespace detail

// Explicit uint64 seed semantics: preserve both words, high word first.
AF3COMPAT_RNG_HD inline Key seedKey(uint64_t seed) {
  return Key{static_cast<uint32_t>(seed >> 32), static_cast<uint32_t>(seed)};
}

AF3COMPAT_RNG_HD inline Key threefry(Key key, uint32_t c0, uint32_t c1) {
  const uint32_t ks[3] = {key.a, key.b, key.a ^ key.b ^ 0x1bd11bdaU};
  const unsigned int rotations[8] = {13, 15, 26, 6, 17, 29, 16, 24};
  uint32_t x0 = c0 + ks[0];
  uint32_t x1 = c1 + ks[1];
  for (unsigned int block = 0; block < 5; ++block) {
    for (unsigned int r = 0; r < 4; ++r) {
      x0 += x1;
      x1 = detail::rotateLeft(x1, rotations[4 * (block & 1U) + r]) ^ x0;
    }
    x0 += ks[(block + 1) % 3];
    x1 += ks[(block + 2) % 3] + (block + 1);
  }
  return Key{x0, x1};
}

// Returns element index of jax.random.split(key, shape), for any shape whose
// row-major flattened array contains index. No shape-dependent pairing occurs.
AF3COMPAT_RNG_HD inline Key split(Key key, uint64_t index) {
  return threefry(key, static_cast<uint32_t>(index >> 32),
                  static_cast<uint32_t>(index));
}

AF3COMPAT_RNG_HD inline Key foldIn(Key key, uint32_t data) {
  return threefry(key, 0U, data);
}

AF3COMPAT_RNG_HD inline uint32_t bits(Key key, uint64_t index) {
  const Key words = split(key, index);
  return words.a ^ words.b;
}

AF3COMPAT_RNG_HD inline float normal(Key key, uint64_t index) {
  // 0xbf7fffff == nextafter(-1.0f, 0.0f); sqrt(2) rounded to float32.
  const float lo = detail::floatFromBits(0xbf7fffffU);
  const float u = detail::uniformFromBits(bits(key, index), lo, 1.0f);
  return detail::mul(1.4142135623730950488f, detail::inverseErf32(u));
}

AF3COMPAT_RNG_HD inline float gumbel(Key key, uint64_t index) {
  // Low mode: tiny is the smallest *normal* binary32 value, not denorm_min.
  const float u = detail::uniformFromBits(
      bits(key, index), detail::floatFromBits(0x00800000U), 1.0f);
  return -detail::logarithm(-detail::logarithm(u));
}

// rot12[0..8]: rotation rows e0,e1,cross(e0,e1); rot12[9..11]: translation.
// Coordinates transform as a row vector: centered_position[i] * rotation[i,j].
// The caller must provide storage for twelve floats. This function allocates
// nothing dynamically and is safe for independent calls in device threads.
AF3COMPAT_RNG_HD inline void augmentation(Key augmentationKey, float* rot12) {
  const Key rotationKey = split(augmentationKey, 0);
  const Key translationKey = split(augmentationKey, 1);
  float v0[3], v1[3];
  for (int i = 0; i < 3; ++i) {
    v0[i] = normal(rotationKey, static_cast<uint64_t>(i));
    v1[i] = normal(rotationKey, static_cast<uint64_t>(i + 3));
  }
  const float n0 = detail::maximum(
      1.0e-10f, detail::squareRoot(detail::dot3(v0, v0)));
  for (int i = 0; i < 3; ++i) rot12[i] = detail::divide(v0[i], n0);
  const float projection = detail::dot3(v1, rot12);
  for (int i = 0; i < 3; ++i) {
    v1[i] = detail::sub(v1[i], detail::mul(rot12[i], projection));
  }
  const float n1 = detail::maximum(
      1.0e-10f, detail::squareRoot(detail::dot3(v1, v1)));
  for (int i = 0; i < 3; ++i) rot12[3 + i] = detail::divide(v1[i], n1);
  rot12[6] = detail::sub(detail::mul(rot12[1], rot12[5]),
                         detail::mul(rot12[2], rot12[4]));
  rot12[7] = detail::sub(detail::mul(rot12[2], rot12[3]),
                         detail::mul(rot12[0], rot12[5]));
  rot12[8] = detail::sub(detail::mul(rot12[0], rot12[4]),
                         detail::mul(rot12[1], rot12[3]));
  for (int i = 0; i < 3; ++i) {
    rot12[9 + i] = normal(translationKey, static_cast<uint64_t>(i));
  }
}

// Host-only schedules, NOT a general Haiku interpreter. Assume partitionable
// Threefry, a fresh PRNGSequence(seedKey(seed)), reserve size == 1, and
// Model.__call__(key=None). The explicit model/recycle/MSA key tree is separate
// from the managed root used by next_rng_key inside layer_stack.
inline Key modelKey(uint32_t seed) {
  return split(seedKey(seed), 1);
}

// EMPTY-TRUNK-ONLY legacy overload: no managed consumers between the initial
// model key and diffusion. Not valid for the ordinary stack-enabled model.
// fori_loop reservations alone merely buffer the next key, even if repeated.
inline Key diffusionKey(uint32_t seed) {
  return split(split(seedKey(seed), 0), 1);
}

// Ordinary supplied stack-enabled model APPLY schedule, pinned Haiku 0.0.16.
// Each layer_stack.__call__ consumes TWO outer managed keys: its initial
// maybe_next_rng_key and _get_rng_stack. lift_with_state's apply branch only
// reads params/state; it neither calls the initializer nor consumes another key.
// Per pass: 2 per template slot, then 2 for MSA and 2 for pairformer. Inner
// layer RNGs are split from explicit keys, not from this outer managed root.
//
// passes == num_recycles + 1 (positive); templateSlots is the PADDED dimension,
// not the number of real hits. pipeline.Config.max_templates defaults to 4,
// and features.Templates.compute_features pads to max_templates, even with no
// hits. Nondefault padding must be supplied explicitly; do not infer it here.
//
// fori_loop and template hk.scan reserve before entry and after each body.
// With reserve size 1 the stored root can be one key ahead, but its buffered
// next key is unchanged. Advance the logical root once per CONSUMED prior key:
// initial model key + passes * (2 * templateSlots + 4), then take subkey 1.
// Changing managed consumers, disabling stacks, initialization, an explicit
// model key, or a different reserve size invalidates this schedule. This is a
// source-derived schedule; it does not establish actual runtime JAX parity.
inline Key diffusionKey(uint32_t seed, int passes, int templateSlots) {
  if (passes <= 0) {
    throw std::invalid_argument("diffusionKey passes must be positive");
  }
  if (templateSlots < 0) {
    throw std::invalid_argument("diffusionKey templateSlots must be nonnegative");
  }
  const uint64_t priorKeys = UINT64_C(1) + static_cast<uint64_t>(passes) *
      (UINT64_C(2) * static_cast<uint64_t>(templateSlots) + UINT64_C(4));
  Key root = seedKey(seed);
  for (uint64_t i = 0; i < priorKeys; ++i) root = split(root, 0);
  return split(root, 1);
}

// Zero-based trunk pass: recycle split -> retained template key 0 ->
// shuffle_msa sample key 1. Negative pass is a caller error.
// IMPORTANT: AF3's padding-consistent MSA Gumbel for row r is
// gumbel(foldIn(msaKey(seed, pass), r), 0), NOT gumbel(msaKey(...), r).
// Higher-rank padding-consistent grids fold in one coordinate per dimension.
inline Key msaKey(uint32_t seed, int pass) {
  if (pass < 0) throw std::invalid_argument("msaKey pass must be nonnegative");
  Key root = modelKey(seed);
  for (int i = 0; i < pass; ++i) root = split(root, 0);
  const Key recycleKey = split(root, 1);
  return split(split(recycleKey, 0), 1);
}

}  // namespace af3compat

#undef AF3COMPAT_RNG_HD
#endif  // AF3_RED_COMPAT_RNG_H_
