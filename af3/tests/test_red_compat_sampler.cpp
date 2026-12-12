// Added by Biomni. SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Independent native sampler oracle for the mathematical AF3 / AF3-ReD
// reference (DeepMind Technologies Limited, Jun Ohnuki, Kei-ichi Okazaki).
// See ../src/red_compat_sampler.h and RED_NOTICE.md / RED_LICENSE.
// Only the separately tested Apache-2.0 Threefry/normal/rotation primitives are
// shared with production. No framework execution, fixtures, or dependencies.
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror
//        af3/tests/test_red_compat_sampler.cpp -o /tmp/test_red_compat_sampler
// Host -ffast-math/-Ofast is outside the float32 operation-boundary contract.
#include "../src/red_compat_sampler.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <string>

namespace compat_sampler_test {
using af3compat::Key;

inline void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}
inline float plus(float a, float b) { volatile float v = a + b; return v; }
inline float minus(float a, float b) { volatile float v = a - b; return v; }
inline float times(float a, float b) { volatile float v = a * b; return v; }
inline float over(float a, float b) { volatile float v = a / b; return v; }
inline bool sameKey(Key a, Key b) { return a.a == b.a && a.b == b.b; }

inline double& worstError() { static double v = 0; return v; }
inline void close(const std::vector<float>& got, const std::vector<float>& expected,
                  const std::string& name, float atol = 2.e-5f, float rtol = 2.e-6f) {
  require(got.size() == expected.size(), name + ": shape");
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double error = std::abs(static_cast<double>(got[i]) - expected[i]);
    worstError() = std::max(worstError(), error);
    if (!std::isfinite(got[i]) || !std::isfinite(expected[i]) ||
        error > atol + rtol * std::abs(expected[i]))
      throw std::runtime_error(name + ": index " + std::to_string(i) +
          " got " + std::to_string(got[i]) + " expected " + std::to_string(expected[i]) +
          " abs-error " + std::to_string(error));
  }
}

inline std::vector<float> levels(int steps) {
  std::vector<float> out(steps + 1);
  const double upper = std::pow(160., 1. / 7.);
  const double lower = std::pow(.0004, 1. / 7.);
  const float delta = static_cast<float>(lower - upper);
  for (int i = 0; i <= steps; ++i) {
    const float t = i == steps ? 1.f : times(static_cast<float>(i), over(1.f, float(steps)));
    const float base = plus(float(upper), times(t, delta));
    const float square = times(base, base);
    out[i] = times(16.f, times(times(base, square), times(square, square)));
  }
  return out;
}

struct Step {
  float hat, injection, signedStep;
};
inline Step step(float previous, float next) {
  const float hat = times(previous, next > 1.f ? plus(1.f, .8f) : 1.f);
  return {hat, times(1.003f, std::sqrt(minus(times(hat, hat), times(previous, previous)))),
          times(1.5f, minus(next, hat))};
}

// Four tokens (or thirteen for a >256-atom CUDA launch boundary case), with
// padded, fractional, zero, and sub-epsilon mask sums in addition to dense.
inline std::vector<float> mask(int dense, int kind, int tokens = 4) {
  std::vector<float> m(static_cast<std::size_t>(dense) * tokens, 1.f);
  for (std::size_t a = 0; a < m.size(); ++a) {
    if (kind == 1) m[a] = (a % dense >= 4 || a % 11 == 0) ? 0.f : 1.f;
    if (kind == 2) m[a] = 0.f;
    if (kind == 3) m[a] = a % 3 ? .25f : 0.f;
    if (kind == 4) m[a] = a == 1 ? 2.e-8f : 0.f;
  }
  return m;
}

inline std::vector<float> initial(Key root, int samples, std::size_t atoms, float sigma) {
  std::vector<float> x(static_cast<std::size_t>(samples) * atoms * 3);
  const Key noise = af3compat::split(root, 1);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = times(sigma, af3compat::normal(noise, i));
  return x;
}

struct Frame {
  std::vector<float> augmented, noisy, denoised, updated;
};

// Nontrivial deterministic denoiser, independent of production math helpers.
// It mixes XYZ, the preceding atom within the SAME sample, a bounded nonlinear
// term, and local positional offsets. Padding is masked only at this denoiser.
inline std::vector<float> denoise(const std::vector<float>& noisy,
                                const std::vector<float>& m, float hat) {
  const std::size_t stride = m.size() * 3;
  const float shrink = over(1.f, plus(1.f, times(.03f, hat)));
  std::vector<float> out(noisy.size());
  for (std::size_t i = 0; i < noisy.size(); ++i) {
    const std::size_t local = i % stride, atom = local / 3, d = local % 3;
    const std::size_t base = i - local;
    const float neighbor = noisy[base + ((atom + m.size() - 1) % m.size()) * 3 + d];
    const float cross = noisy[base + atom * 3 + (d + 1) % 3];
    const float bounded = over(noisy[i], plus(1.f, std::abs(noisy[i])));
    const float offset = times(float(int(local % 11) - 5), .012f);
    const float mixed = plus(minus(plus(times(.23f, noisy[i]), times(.11f, cross)),
                                   times(.07f, neighbor)),
                             plus(times(.015f, bounded), offset));
    out[i] = times(m[atom], times(shrink, mixed));
  }
  return out;
}

// Independent expression of masked mean, row-vector rigid transform, per-sample
// key carry, noise addition (including padding), and unmasked Euler update.
inline Frame advance(const std::vector<float>& positions, const std::vector<float>& m,
                     std::vector<Key>& keys, const Step& p) {
  Frame f;
  f.augmented.resize(positions.size());
  f.noisy.resize(positions.size());
  f.updated.resize(positions.size());
  const std::size_t atoms = m.size(), stride = atoms * 3;
  for (std::size_t s = 0; s < keys.size(); ++s) {
    const Key old = keys[s];
    const Key noise = af3compat::split(old, 1);
    const Key aug = af3compat::split(old, 2);
    keys[s] = af3compat::split(old, 0);
    float weight = 0.f, center[3] = {}, rotation[12];
    for (std::size_t a = 0; a < atoms; ++a) {
      weight = plus(weight, m[a]);
      for (int d = 0; d < 3; ++d)
        center[d] = plus(center[d], times(positions[s * stride + a * 3 + d], m[a]));
    }
    for (float& c : center) c = over(c, std::max(weight, 1.e-6f));
    af3compat::augmentation(aug, rotation);
    for (std::size_t a = 0; a < atoms; ++a) {
      float shifted[3];
      for (int d = 0; d < 3; ++d)
        shifted[d] = minus(positions[s * stride + a * 3 + d], center[d]);
      for (int d = 0; d < 3; ++d) {
        const std::size_t i = s * stride + a * 3 + d;
        float value = times(shifted[0], rotation[d]);
        value = plus(value, times(shifted[1], rotation[3 + d]));
        value = plus(value, times(shifted[2], rotation[6 + d]));
        f.augmented[i] = times(plus(value, rotation[9 + d]), m[a]);
        f.noisy[i] = plus(f.augmented[i], times(p.injection, af3compat::normal(noise, a * 3 + d)));
      }
    }
  }
  f.denoised = denoise(f.noisy, m, p.hat);
  for (std::size_t i = 0; i < positions.size(); ++i)
    f.updated[i] = plus(f.noisy[i],
        times(p.signedStep, over(minus(f.noisy[i], f.denoised[i]), p.hat)));
  return f;
}

struct Trajectory {
  std::vector<float> schedule, start;
  std::vector<Frame> frames;
};
inline Trajectory reference(Key root, int samples, const std::vector<float>& m, int steps) {
  Trajectory t;
  t.schedule = levels(steps);
  t.start = initial(root, samples, m.size(), t.schedule.front());
  std::vector<Key> keys(samples);
  for (int s = 0; s < samples; ++s)
    keys[s] = af3compat::split(af3compat::split(root, 0), s);
  auto x = t.start;
  for (int i = 0; i < steps; ++i) {
    t.frames.push_back(advance(x, m, keys, step(t.schedule[i], t.schedule[i + 1])));
    x = t.frames.back().updated;
  }
  return t;
}

inline std::vector<float> runCpu(Key root, int samples, const std::vector<float>& m,
                                 int steps, bool compare = true) {
  const auto expected = reference(root, samples, m, steps);
  const auto schedule = af3compat::compatLevels(steps);
  close(schedule, expected.schedule, "schedule", 0.f, 0.f);
  auto x = af3compat::compatInitial(root, samples, m.size(), schedule.front());
  close(x, expected.start, "initial", 0.f, 0.f);
  auto keys = af3compat::compatSampleKeys(root, samples);
  for (int i = 0; i < steps; ++i) {
    std::vector<Key> noise(samples), aug(samples);
    for (int s = 0; s < samples; ++s) {
      const auto k = af3compat::compatStepKeys(keys[s]);
      noise[s] = k.noise; aug[s] = k.augmentation;
      require(sameKey(k.next, af3compat::split(keys[s], 0)) &&
              sameKey(k.noise, af3compat::split(keys[s], 1)) &&
              sameKey(k.augmentation, af3compat::split(keys[s], 2)), "split3 key order");
      keys[s] = k.next;
    }
    const auto p = af3compat::compatStep(schedule[i], schedule[i + 1]);
    const auto a = af3compat::compatAugment(x, m, aug);
    const auto n = af3compat::compatInject(a, m.size(), noise, p.injected);
    const auto d = denoise(n, m, p.tHat);
    x = af3compat::compatEuler(n, d, p);
    if (compare) {
      close(a, expected.frames[i].augmented, "augmented");
      close(n, expected.frames[i].noisy, "noisy");
      close(d, expected.frames[i].denoised, "denoised");
      close(x, expected.frames[i].updated, "updated");
    }
  }
  return x;
}

template<class F> inline void rejects(F function, const char* name) {
  bool threw = false;
  try { function(); } catch (const std::invalid_argument&) { threw = true; }
  require(threw, std::string("input validation: ") + name);
}

inline void contracts() {
  rejects([] { af3compat::compatLevels(0); }, "zero steps");
  rejects([] { af3compat::compatLevels(-1); }, "negative steps");
  rejects([] { af3compat::compatLevels(std::numeric_limits<int>::max()); }, "INT_MAX steps");
  rejects([] { af3compat::compatSize(0, 1); }, "empty samples");
  rejects([] { af3compat::compatSize(1, 0); }, "empty atoms");
  rejects([] { af3compat::compatSize(std::numeric_limits<std::size_t>::max(), 2); }, "size overflow");
  rejects([] { af3compat::compatAugment({1.f}, {1.f}, {{0, 1}}); }, "augmentation shape");
  rejects([] { af3compat::compatInject({1.f}, 1, {{0, 1}}, 1.f); }, "noise shape");
  rejects([] { af3compat::compatEuler({1.f}, {}, af3compat::compatStep(2, 1)); }, "Euler shape");
  for (int steps : {1, 3, 7, 24, 200}) {
    const auto v = af3compat::compatLevels(steps);
    require(v.size() == std::size_t(steps + 1), "steps+1 levels, no appended zero");
    require(std::abs(v.front() - 2560.f) < .002f &&
            std::abs(v.back() - .0064f) < 2.e-7f, "schedule endpoints");
    for (int i = 1; i <= steps; ++i) require(v[i] < v[i - 1] && v[i] > 0, "monotone schedule");
    for (int i = 0; i <= steps; ++i) {
      const double t = double(i) / steps;
      const double exact = 16. * std::pow(std::pow(160., 1. / 7.) +
          t * (std::pow(.0004, 1. / 7.) - std::pow(160., 1. / 7.)), 7);
      require(std::abs(v[i] - exact) <= 8.e-6 * exact, "schedule vs double mathematical power");
    }
  }
  require(af3compat::compatStep(2.f, 1.f).injected == 0.f, "gamma compares NEXT with strict > 1");
  require(af3compat::compatStep(2.f, std::nextafter(1.f, 2.f)).injected > 0, "gamma above threshold");
  require(af3compat::compatStep(2.f, 1.5f).scaledDt < 0, "signed ReD timestep");
  // Probe mask denominator directly using nontrivial fixed coordinates.
  const std::vector<float> x = {10.f, -3.f, 2.f, -8.f, 7.f, 9.f};
  const Key key = af3compat::seedKey(77);
  float r[12]; af3compat::augmentation(key, r);
  for (const auto& m : {std::vector<float>{1.f, 0.f}, std::vector<float>{2.e-8f, 0.f}}) {
    const auto actual = af3compat::compatAugment(x, m, {key});
    const float factor = over(m[0], std::max(m[0], 1.e-6f));
    float shifted[3];
    for (int d = 0; d < 3; ++d) shifted[d] = minus(x[d], times(x[d], factor));
    std::vector<float> expected(6, 0.f);
    for (int d = 0; d < 3; ++d)
      expected[d] = times(plus(plus(plus(times(shifted[0], r[d]),
          times(shifted[1], r[3 + d])), times(shifted[2], r[6 + d])), r[9 + d]), m[0]);
    close(actual, expected, "max(sum(mask),epsilon), not sum+epsilon", 1.e-7f, 1.e-7f);
  }
}

inline void invariants() {
  const auto m = mask(7, 1);
  const auto root = af3compat::seedKey(20240501);
  const auto one = af3compat::compatInitial(root, 1, m.size(), 1.f);
  const auto three = af3compat::compatInitial(root, 3, m.size(), 1.f);
  require(std::equal(one.begin(), one.end(), three.begin()), "global initial first sample is shape invariant");
  require(!std::equal(one.begin(), one.end(), three.begin() + one.size()),
          "global initial sample1 is not a repeated single-sample draw");
  require(one[0] != 0 && m[0] == 0, "initial positions are UNMASKED");
  const auto other = af3compat::compatInitial(af3compat::seedKey(20240502), 1, m.size(), 1.f);
  require(one != other, "different diffusion keys change initial positions");
  const auto t = reference(root, 3, m, 7);
  require(t.frames.front().augmented[0] == 0.f &&
          t.frames.front().noisy[0] != 0.f && t.frames.front().updated[0] != 0.f,
          "padding is zero after augmentation, noisy after injection, NOT Euler-remasked");
  const auto x1 = runCpu(root, 1, m, 24), x3 = runCpu(root, 3, m, 24);
  require(std::equal(x1.begin(), x1.end(), x3.begin()), "trajectory sample0 is batch-size invariant");
  require(!std::equal(x1.begin(), x1.end(), x3.begin() + x1.size()), "sample streams distinct");
  const std::vector<uint64_t> seeds = {0, 19, (uint64_t(1) << 32) + 19};
  std::vector<std::vector<float>> forward;
  for (uint64_t s : seeds) forward.push_back(runCpu(af3compat::seedKey(s), 3, m, 7));
  for (std::size_t i = seeds.size(); i-- > 0;)
    require(forward[i] == runCpu(af3compat::seedKey(seeds[i]), 3, m, 7),
            "seed-order independence, including high seed word");
  require(forward[0] != forward[1] && forward[1] != forward[2], "different-seed final trajectories");
}

inline int testCpu() {
  contracts();
  invariants();
  int cases = 0;
  for (int dense : {7, 24})
    for (int samples : {1, 3})
      for (int kind = 0; kind < 5; ++kind)
        for (int steps : {1, 3, 7, 24}) {
          runCpu(af3compat::seedKey(9137 + cases), samples, mask(dense, kind), steps);
          ++cases;
        }
  std::cout << "Compatibility sampler CPU: " << cases
            << " trajectory cases + contracts/invariants; max absolute stage error "
            << worstError() << '\n';
  return 0;
}
}  // namespace compat_sampler_test

#ifndef AF3COMPAT_SAMPLER_TEST_NO_MAIN
int main() {
  try { return compat_sampler_test::testCpu(); }
  catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
#endif
