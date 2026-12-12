// Added by Biomni. SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Mathematical adaptation of AF3 / AF3-ReD diffusion_head.py; see
// red_compat_sampler.h for attribution, reference, and numerical contract.
// RNG code in red_compat_rng.h retains its Apache-2.0 license.
#ifndef AF3_RED_COMPAT_SAMPLER_CUH_
#define AF3_RED_COMPAT_SAMPLER_CUH_

#include "red_cuda.cuh"
#include "red_compat_rng.h"
#include "red_compat_trace.h"
#include "red_compat_sampler.h"
#include <functional>

namespace af3compat {
namespace sampler_cuda {

static __global__ void initial(float* x, Key noiseKey, float sigma, std::size_t total) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) x[i] = detail::mul(normal(noiseKey, i), sigma);
}

static __global__ void advance(Key* keys, Key* noiseKeys, float* rotations, int samples) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= samples) return;
  const Key key = keys[s];
  keys[s] = split(key, 0);
  noiseKeys[s] = split(key, 1);
  augmentation(split(key, 2), rotations + static_cast<std::size_t>(s) * 12);
}

// One serial reduction per sample matches the standalone reference ordering.
// This deliberately favors reproducible compatibility over the ordinary
// sampler's faster warp reduction. No allocation or synchronization in-kernel.
static __global__ void centroid(const float* x, const float* mask,
                                std::size_t atoms, float* centers) {
  if (threadIdx.x) return;
  const std::size_t s = blockIdx.x;
  float c[3] = {}, sum = 0;
  for (std::size_t a = 0; a < atoms; ++a) {
    sum = detail::add(sum, mask[a]);
    for (int d = 0; d < 3; ++d)
      c[d] = detail::add(c[d], detail::mul(mask[a], x[(s * atoms + a) * 3 + d]));
  }
  for (int d = 0; d < 3; ++d)
    centers[s * 3 + d] = detail::divide(c[d], detail::maximum(sum, 1.e-6f));
}

// One thread per atom: all three inputs must be read before overwriting x.
// x is the stage-05 augmented tensor; noisy is stage 06 (including padded atoms).
static __global__ void augmentNoise(float* x, float* noisy, const float* mask,
    const float* centers, const float* rotations, const Key* noiseKeys,
    float injected, std::size_t atoms, std::size_t totalAtoms) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= totalAtoms) return;
  const std::size_t s = i / atoms, a = i % atoms;
  const float* r = rotations + s * 12;
  float p[3];
  for (int d = 0; d < 3; ++d) p[d] = detail::sub(x[i * 3 + d], centers[s * 3 + d]);
  for (int d = 0; d < 3; ++d) {
    const float v = detail::add(detail::add(
        detail::mul(p[0], r[d]), detail::mul(p[1], r[3 + d])),
        detail::mul(p[2], r[6 + d]));
    const float augmented = detail::mul(detail::add(v, r[9 + d]), mask[a]);
    x[i * 3 + d] = augmented;
    noisy[i * 3 + d] = detail::add(augmented,
        detail::mul(injected, normal(noiseKeys[s], a * 3 + d)));
  }
}

static __global__ void euler(float* x, const float* noisy, const float* denoised,
                            float tHat, float scaledDt, std::size_t total) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) {
    const float derivative = detail::divide(detail::sub(noisy[i], denoised[i]), tHat);
    x[i] = detail::add(noisy[i], detail::mul(scaledDt, derivative));
  }
}

}  // namespace sampler_cuda
}  // namespace af3compat

#ifndef AF3COMPAT_KERNELS_ONLY
// Include after common.cuh and NS are declared; no DiffusionOptions dependency,
// so it may precede that struct in sampler.cuh. All work uses STREAM. The
// denoiser must enqueue there, preserve noisy, and return a device tensor valid
// through the Euler launch. The third argument points to the uploaded scalar
// tHat, NOT a host pointer; onLevels receives the same tHat sequence.
//
// A call is ONE diffusion seed group: diffusionKey is authoritative (resolved
// by the caller from managed recycle/template PRNG slots). seeds.size() == NS;
// seeds' VALUES are diagnostic labels only, not per-sample PRNG inputs.
//
// Traces: 02_keys step 0 = diffusionKey's two uint32 words; 03_levels step 0 =
// steps+1 schedule; 04_initial step 0 = NS*atoms*3; stages 05..08 steps 1..N =
// whole batch. Files use seeds.front() and group. No diagnostic download or
// synchronization occurs when tracing is disabled; final result download is
// always necessary. Scratch lifetimes follow the ordinary sampler contract.
inline std::vector<float> sampleCompat(int steps, const std::vector<uint64_t>& seeds,
    const std::vector<float>& mask,
    const std::function<const float*(const float*, float, const float*)>& denoiseFn,
    const std::function<void(const std::vector<float>&)>& onLevels,
    const std::string& traceDir, int group, af3compat::Key diffusionKey,
    af3red::DeviceBias* red) {
  using namespace af3compat;
  const auto levels = compatLevels(steps);
  if (seeds.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      seeds.size() != static_cast<std::size_t>(NS) || !denoiseFn)
    throw std::invalid_argument("Compatibility sampler requires seeds.size()==NS and a denoiser");
  const std::size_t atoms = mask.size(), total = compatSize(seeds.size(), atoms);
  for (float m : mask)
    if (!std::isfinite(m) || m < 0)
      throw std::invalid_argument("Compatibility sampler requires finite nonnegative masks");
  const int samples = static_cast<int>(seeds.size());
  Trace trace(traceDir, seeds.front(), group);
  const bool tracing = !traceDir.empty();
  if (tracing) {
    const uint32_t words[] = {diffusionKey.a, diffusionKey.b};
    trace.words("02_keys", 0, words, 2);
    trace.floats("03_levels", 0, levels.data(), levels.size());
  }
  const auto keys = compatSampleKeys(diffusionKey, seeds.size());
  std::vector<float> tHats(steps);
  for (int i = 0; i < steps; ++i) tHats[i] = compatStep(levels[i], levels[i + 1]).tHat;
  if (onLevels) onLevels(tHats);
  float* x = scratch<float>("compat.sample.x", total);
  float* noisy = scratch<float>("compat.sample.noisy", total);
  float* dMask = scratch<float>("compat.sample.mask", atoms);
  float* centers = scratch<float>("compat.sample.centers", seeds.size() * 3);
  float* rotations = scratch<float>("compat.sample.rotations", seeds.size() * 12);
  float* dLevels = scratch<float>("compat.sample.levels", tHats.size());
  Key* dKeys = scratch<Key>("compat.sample.keys", keys.size());
  Key* noiseKeys = scratch<Key>("compat.sample.noise_keys", keys.size());
  CK(cudaMemcpyAsync(dMask, mask.data(), atoms * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(dKeys, keys.data(), keys.size() * sizeof(Key), cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(dLevels, tHats.data(), tHats.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  sampler_cuda::initial<<<blocks(total), 256, 0, STREAM>>>(
      x, split(diffusionKey, 1), levels.front(), total);
  CK(cudaGetLastError());
  const auto traceTensor = [&](const char* stage, int step, const float* device) {
    if (tracing) {
      const auto host = download(device, total);
      trace.floats(stage, step, host.data(), host.size());
    }
  };
  traceTensor("04_initial", 0, x);
  for (int i = 0; i < steps; ++i) {
    const auto step = compatStep(levels[i], levels[i + 1]);
    sampler_cuda::advance<<<blocks(seeds.size()), 256, 0, STREAM>>>(
        dKeys, noiseKeys, rotations, samples);
    sampler_cuda::centroid<<<samples, 1, 0, STREAM>>>(x, dMask, atoms, centers);
    sampler_cuda::augmentNoise<<<blocks(total / 3), 256, 0, STREAM>>>(
        x, noisy, dMask, centers, rotations, noiseKeys, step.injected, atoms, total / 3);
    CK(cudaGetLastError());
    traceTensor("05_augmented", i + 1, x);
    traceTensor("06_noisy", i + 1, noisy);
    const float* denoised = denoiseFn(noisy, step.tHat, dLevels + i);
    if (!denoised) throw std::runtime_error("Compatibility denoiser returned null");
    traceTensor("07_denoised", i + 1, denoised);
    sampler_cuda::euler<<<blocks(total), 256, 0, STREAM>>>(
        x, noisy, denoised, step.tHat, step.scaledDt, total);
    CK(cudaGetLastError());
    // Algebraically ReD adds g_bias to the derivative BEFORE multiplying by
    // scaledDt. DeviceBias instead adds scaledDt*g_bias to the baseline result:
    // mathematically equivalent, potentially different float32 rounding.
    if (red) red->apply(noisy, x, step.next, step.scaledDt);
    traceTensor("08_updated", i + 1, x);
  }
  return download(x, total);
}
#endif  // AF3COMPAT_KERNELS_ONLY
#endif  // AF3_RED_COMPAT_SAMPLER_CUH_
