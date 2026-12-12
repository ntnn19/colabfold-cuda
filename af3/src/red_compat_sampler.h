// Added by Biomni. SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Mathematical adaptation of AlphaFold 3 diffusion_head.py (Copyright 2024
// DeepMind Technologies Limited) and AF3-ReD sample() by Jun Ohnuki and
// Kei-ichi Okazaki. See RED_NOTICE.md / RED_LICENSE and
// https://creativecommons.org/licenses/by-nc-sa/4.0/ .
// RNG implementation remains separately licensed Apache-2.0; see
// red_compat_rng.h. No model weights, framework, or device dependency.
#ifndef AF3_RED_COMPAT_SAMPLER_H_
#define AF3_RED_COMPAT_SAMPLER_H_

#include "red_compat_rng.h"
#include <cstddef>
#include <limits>
#include <vector>

namespace af3compat {

// Float32 operation boundaries are deliberate, including division BEFORE the
// Euler timestep multiplication. No FMA, reciprocal multiplication, or Euler
// remasking. XLA may contract operations, use a different integer-power chain,
// or reduce the centroid in a different order: numerical, NOT bitwise parity
// with every XLA backend is the contract.
// Compile the HOST reference without -ffast-math/-Ofast: those flags permit
// approximate division and reassociation despite float32 volatile stores.
// The CUDA kernels instead explicitly select rn intrinsics, including under
// nvcc --use_fast_math (do not separately enable host -ffast-math).
inline float compatSchedule(float t) {
  // The original Python scalar powers and their difference are evaluated in
  // double BEFORE conversion to weak float32 array operands. In particular,
  // delta is not subtract(round(lo), round(hi)).
  const double hi = std::pow(160.0, 1.0 / 7.0);
  const double lo = std::pow(0.0004, 1.0 / 7.0);
  const float b = detail::add(static_cast<float>(hi),
      detail::mul(t, static_cast<float>(lo - hi)));
  const float b2 = detail::mul(b, b);
  const float b3 = detail::mul(b, b2);
  const float b4 = detail::mul(b2, b2);
  return detail::mul(16.0f, detail::mul(b3, b4));
}

inline std::vector<float> compatLevels(int steps) {
  if (steps < 1 || steps == std::numeric_limits<int>::max())
    throw std::invalid_argument("Compatibility sampler requires 1 <= steps < INT_MAX");
  std::vector<float> levels(static_cast<std::size_t>(steps) + 1);
  const float spacing = detail::divide(1.0f, static_cast<float>(steps));
  for (int i = 0; i <= steps; ++i)
    levels[i] = compatSchedule(i == steps ? 1.0f :
        detail::mul(static_cast<float>(i), spacing));
  return levels;
}

struct CompatStep {
  float previous, next, tHat, injected, dt, scaledDt;
};

inline CompatStep compatStep(float previous, float next) {
  CompatStep s{};
  s.previous = previous;
  s.next = next;
  s.tHat = detail::mul(previous, detail::add(1.0f, next > 1.0f ? 0.8f : 0.0f));
  s.injected = detail::mul(1.003f, detail::squareRoot(
      detail::sub(detail::mul(s.tHat, s.tHat), detail::mul(previous, previous))));
  s.dt = detail::sub(next, s.tHat);
  s.scaledDt = detail::mul(1.5f, s.dt);
  return s;
}

struct CompatStepKeys {
  Key next, noise, augmentation;
};

inline CompatStepKeys compatStepKeys(Key sampleKey) {
  return {split(sampleKey, 0), split(sampleKey, 1), split(sampleKey, 2)};
}

inline std::vector<Key> compatSampleKeys(Key diffusionKey, std::size_t samples) {
  std::vector<Key> result(samples);
  const Key sampleRoot = split(diffusionKey, 0);
  for (std::size_t s = 0; s < samples; ++s) result[s] = split(sampleRoot, s);
  return result;
}

inline std::size_t compatSize(std::size_t samples, std::size_t atoms) {
  if (!samples || !atoms || atoms > std::numeric_limits<std::size_t>::max() / 3 ||
      samples > std::numeric_limits<std::size_t>::max() / (atoms * 3))
    throw std::invalid_argument("Invalid compatibility sampler dimensions");
  return samples * atoms * 3;
}

// Initial normal is ONE draw of shape (samples, atoms, 3), not a vmap of
// independently keyed draws. Masked coordinates deliberately start nonzero.
inline std::vector<float> compatInitial(Key diffusionKey, std::size_t samples,
                                        std::size_t atoms, float sigma) {
  std::vector<float> x(compatSize(samples, atoms));
  const Key noiseKey = split(diffusionKey, 1);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = detail::mul(normal(noiseKey, i), sigma);
  return x;
}

inline void compatCheckShape(const std::vector<float>& x,
                             const std::vector<float>& mask, std::size_t samples) {
  if (x.size() != compatSize(samples, mask.size()))
    throw std::invalid_argument("Compatibility sampler position/mask shape mismatch");
}

// Fixed serial reduction is a reference ordering, not a promise about an XLA
// parallel sum. Accept fractional masks: mask_mean multiplies, not selects.
inline std::vector<float> compatAugment(const std::vector<float>& x,
    const std::vector<float>& mask, const std::vector<Key>& augmentationKeys) {
  compatCheckShape(x, mask, augmentationKeys.size());
  const std::size_t atoms = mask.size();
  std::vector<float> out(x.size());
  for (std::size_t s = 0; s < augmentationKeys.size(); ++s) {
    float center[3] = {}, sum = 0, rot[12];
    for (std::size_t a = 0; a < atoms; ++a) {
      sum = detail::add(sum, mask[a]);
      for (int d = 0; d < 3; ++d)
        center[d] = detail::add(center[d],
            detail::mul(mask[a], x[(s * atoms + a) * 3 + d]));
    }
    for (float& c : center) c = detail::divide(c, detail::maximum(sum, 1.e-6f));
    augmentation(augmentationKeys[s], rot);
    for (std::size_t a = 0; a < atoms; ++a) {
      float p[3];
      for (int d = 0; d < 3; ++d)
        p[d] = detail::sub(x[(s * atoms + a) * 3 + d], center[d]);
      for (int d = 0; d < 3; ++d) {
        const float v = detail::add(detail::add(
            detail::mul(p[0], rot[d]), detail::mul(p[1], rot[3 + d])),
            detail::mul(p[2], rot[6 + d]));
        out[(s * atoms + a) * 3 + d] =
            detail::mul(detail::add(v, rot[9 + d]), mask[a]);
      }
    }
  }
  return out;
}

inline std::vector<float> compatInject(const std::vector<float>& augmented,
    std::size_t atoms, const std::vector<Key>& noiseKeys, float injected) {
  if (augmented.size() != compatSize(noiseKeys.size(), atoms))
    throw std::invalid_argument("Compatibility sampler noise shape mismatch");
  const std::size_t stride = atoms * 3;
  std::vector<float> out(augmented.size());
  for (std::size_t i = 0; i < out.size(); ++i)
    out[i] = detail::add(augmented[i],
        detail::mul(injected, normal(noiseKeys[i / stride], i % stride)));
  return out;
}

inline std::vector<float> compatEuler(const std::vector<float>& noisy,
    const std::vector<float>& denoised, const CompatStep& step) {
  if (noisy.size() != denoised.size() || !(step.tHat > 0))
    throw std::invalid_argument("Compatibility sampler Euler shape/level mismatch");
  std::vector<float> out(noisy.size());
  for (std::size_t i = 0; i < out.size(); ++i) {
    const float derivative = detail::divide(detail::sub(noisy[i], denoised[i]), step.tHat);
    out[i] = detail::add(noisy[i], detail::mul(step.scaledDt, derivative));
  }
  return out;
}

}  // namespace af3compat
#endif  // AF3_RED_COMPAT_SAMPLER_H_
