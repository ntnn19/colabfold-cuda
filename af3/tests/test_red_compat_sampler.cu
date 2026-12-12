// Added by Biomni. SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Native GPU trajectory tests of the ACTUAL production sampleCompat driver
// and kernels, against the independent CPU oracle in the neighboring .cpp.
// Mathematical reference/license attribution: red_compat_sampler.h.
//
// No full application, weights, cuBLAS, Python, or framework dependencies.
// Build/run (choose -arch for the available GPU):
// nvcc -std=c++17 -O2 -arch=sm_80 af3/tests/test_red_compat_sampler.cu \
//      -o /tmp/test_red_compat_sampler_cuda && /tmp/test_red_compat_sampler_cuda
// Repeat with --use_fast_math to check the explicit rn arithmetic boundaries.
// Exit 77 means SKIP (no usable CUDA device), never a passing GPU test.
//
// We exercise the optional driver as well as its kernels using only tiny
// stand-ins for the common.cuh allocation/stream globals. Downstream users
// needing just the kernels can instead define AF3COMPAT_KERNELS_ONLY.
#define AF3COMPAT_SAMPLER_TEST_NO_MAIN
#include "test_red_compat_sampler.cpp"
#include "red_independent_reference.h"
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <unistd.h>

namespace cst = compat_sampler_test;
namespace ri = red_independent;

inline void samplerCudaCheck(cudaError_t e, const char* expression, int line) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string(expression) + " line " + std::to_string(line) +
                             ": " + cudaGetErrorString(e));
}
#define CK(e) samplerCudaCheck((e), #e, __LINE__)
inline cudaStream_t STREAM = nullptr;
inline int NS = 1;
struct SamplerAllocation { void* pointer = nullptr; std::size_t bytes = 0; };
inline std::map<std::string, SamplerAllocation> samplerAllocations;
inline std::size_t samplerDownloads = 0;

template<class T> T* scratch(const std::string& name, std::size_t n) {
  auto& a = samplerAllocations[name];
  if (a.bytes < n * sizeof(T)) {
    if (a.pointer) CK(cudaFree(a.pointer));
    a.pointer = nullptr; a.bytes = 0;
    CK(cudaMalloc(&a.pointer, n * sizeof(T)));
    a.bytes = n * sizeof(T);
  }
  return static_cast<T*>(a.pointer);
}
inline unsigned blocks(std::size_t n, int t = 256) {
  return static_cast<unsigned>((n + t - 1) / t);
}
inline std::vector<float> download(const float* device, std::size_t n) {
  ++samplerDownloads;
  std::vector<float> host(n);
  CK(cudaMemcpyAsync(host.data(), device, n * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  return host;
}

#include "../src/red_compat_sampler.cuh"

namespace {
// This kernel is deliberately a denoiser fixture, not production sampler
// logic. Its independent CPU implementation uses only volatile float math.
__global__ void deterministicDenoiser(const float* noisy, float* out,
    const float* mask, const float* deviceHat, std::size_t atoms, std::size_t total) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const std::size_t stride = atoms * 3, local = i % stride, atom = local / 3, d = local % 3;
  const std::size_t base = i - local;
  const float neighbor = noisy[base + ((atom + atoms - 1) % atoms) * 3 + d];
  const float cross = noisy[base + atom * 3 + (d + 1) % 3];
  const float shrink = __fdiv_rn(1.f, __fadd_rn(1.f, __fmul_rn(.03f, *deviceHat)));
  const float bounded = __fdiv_rn(noisy[i], __fadd_rn(1.f, fabsf(noisy[i])));
  const float offset = __fmul_rn(float(int(local % 11) - 5), .012f);
  const float mixed = __fadd_rn(
      __fsub_rn(__fadd_rn(__fmul_rn(.23f, noisy[i]), __fmul_rn(.11f, cross)),
                __fmul_rn(.07f, neighbor)),
      __fadd_rn(__fmul_rn(.015f, bounded), offset));
  out[i] = __fmul_rn(mask[atom], __fmul_rn(shrink, mixed));
}

struct TempDir {
  std::string path;
  explicit TempDir(bool enabled) {
    if (enabled) {
      char pattern[] = "/tmp/af3compat-sampler.XXXXXX";
      char* result = ::mkdtemp(pattern);
      if (!result) throw std::runtime_error("mkdtemp failed");
      path = result;
    }
  }
  ~TempDir() {
    std::error_code error;
    if (!path.empty()) std::filesystem::remove_all(path, error);
  }
};

std::string tracePath(const std::string& dir, uint64_t seed, int group,
                      const char* stage, int step, const char* extension) {
  std::ostringstream name;
  name << dir << '/' << std::setfill('0') << std::setw(4) << group << "_seed_" << seed
       << '_' << stage << "_step_" << std::setw(4) << step << '.' << extension;
  return name.str();
}
std::vector<uint32_t> readWords(const std::string& path, std::size_t n) {
  std::ifstream file(path, std::ios::binary);
  cst::require(bool(file), "missing trace " + path);
  std::vector<uint32_t> out(n);
  for (auto& word : out) {
    unsigned char bytes[4];
    file.read(reinterpret_cast<char*>(bytes), 4);
    cst::require(file.gcount() == 4, "truncated trace " + path);
    word = uint32_t(bytes[0]) | (uint32_t(bytes[1]) << 8) |
           (uint32_t(bytes[2]) << 16) | (uint32_t(bytes[3]) << 24);
  }
  cst::require(file.peek() == std::char_traits<char>::eof(), "extra trace bytes " + path);
  return out;
}
std::vector<float> readFloats(const std::string& path, std::size_t n) {
  const auto words = readWords(path, n);
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) std::memcpy(&out[i], &words[i], sizeof(float));
  return out;
}

// Stage tolerance: 4e-3 absolute + 8e-5 relative; final result is tighter:
// 2e-4 absolute + 8e-5 relative. Early coordinates are O(1e4); CPU/GPU
// transcendental rounding in normals and Gram-Schmidt is not bit-identical.
// These test tolerances are NOT a measured claim of XLA parity.
std::vector<float> runGpu(af3compat::Key root, int samples, const std::vector<float>& mask,
                          int steps, bool tracing, af3red::DeviceBias* red = nullptr) {
  const auto expected = cst::reference(root, samples, mask, steps);
  const std::size_t total = expected.start.size();
  NS = samples;
  const uint64_t label = (uint64_t(root.a) << 32) | root.b;
  const std::vector<uint64_t> seeds(samples, label);
  TempDir trace(tracing);
  const int group = 7;
  float* fixtureMask = scratch<float>("fixture.mask", mask.size());
  float* fixtureOut = scratch<float>("fixture.out", total);
  CK(cudaMemcpyAsync(fixtureMask, mask.data(), mask.size() * sizeof(float),
                     cudaMemcpyHostToDevice, STREAM));
  int calls = 0, levelCalls = 0;
  const auto denoise = [&](const float* noisy, float hat, const float* deviceHat) {
    cst::require(calls < steps, "too many denoiser calls");
    cst::require(hat == cst::step(expected.schedule[calls], expected.schedule[calls + 1]).hat,
                 "denoiser host tHat");
    float uploaded = 0;
    CK(cudaMemcpyAsync(&uploaded, deviceHat, sizeof(float), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    cst::require(uploaded == hat, "denoiser device tHat pointer and scalar agree");
    deterministicDenoiser<<<blocks(total), 256, 0, STREAM>>>(
        noisy, fixtureOut, fixtureMask, deviceHat, mask.size(), total);
    CK(cudaGetLastError());
    ++calls;
    return static_cast<const float*>(fixtureOut);
  };
  const auto onLevels = [&](const std::vector<float>& hats) {
    ++levelCalls;
    cst::require(calls == 0 && hats.size() == std::size_t(steps),
                 "onLevels is called exactly once before denoising");
    for (int i = 0; i < steps; ++i)
      cst::require(hats[i] == cst::step(expected.schedule[i], expected.schedule[i + 1]).hat,
                   "onLevels tHat sequence");
  };
  const auto before = samplerDownloads;
  const auto answer = sampleCompat(steps, seeds, mask, denoise, onLevels, trace.path, group, root, red);
  cst::require(calls == steps && levelCalls == 1, "driver callback counts");
  cst::require(samplerDownloads - before == (tracing ? std::size_t(2 + 4 * steps) : 1),
               "no diagnostic downloads when trace is disabled");
  cst::close(answer, expected.frames.back().updated, "GPU final", 2.e-4f, 8.e-5f);
  if (tracing) {
    const auto words = readWords(tracePath(trace.path, label, group, "02_keys", 0, "u32"), 2);
    cst::require(words[0] == root.a && words[1] == root.b, "trace records actual initial diffusionKey");
    cst::close(readFloats(tracePath(trace.path, label, group, "03_levels", 0, "f32"), steps + 1),
               expected.schedule, "trace schedule", 0.f, 0.f);
    cst::close(readFloats(tracePath(trace.path, label, group, "04_initial", 0, "f32"), total),
               expected.start, "GPU initial", .004f, 8.e-5f);
    for (int i = 0; i < steps; ++i) {
      const auto& f = expected.frames[i];
      const std::vector<float>* arrays[] = {&f.augmented, &f.noisy, &f.denoised, &f.updated};
      const char* stages[] = {"05_augmented", "06_noisy", "07_denoised", "08_updated"};
      for (int stage = 0; stage < 4; ++stage)
        cst::close(readFloats(tracePath(trace.path, label, group, stages[stage], i + 1, "f32"), total),
                   *arrays[stage], std::string("GPU ") + stages[stage], .004f, 8.e-5f);
    }
    const auto count = std::distance(std::filesystem::directory_iterator(trace.path),
                                     std::filesystem::directory_iterator());
    cst::require(count == 3 + 4 * steps, "one record per requested trace stage only");
  }
  return answer;
}

// Configuration/lifecycle conversion only: expected forces below NEVER call
// production fitCa, gaussianFactor, smoothing, or any production gradient.
af3red::History biasHistory(const ri::Fixture& f, const ri::State& expected) {
  af3red::Layout l;
  l.tokens = f.initial.tokens; l.dense = f.initial.dense;
  l.caSlot = f.initial.slots; l.chain = f.initial.chain;
  l.selected = f.initial.selected; l.live = f.initial.live;
  af3red::Options o;
  o.enabled = f.p.enabled; o.weight = f.p.weight; o.sigma = f.p.sigma;
  o.tmin = f.p.tmin; o.smooth = f.p.smooth; o.restrict = f.p.restrict;
  o.cutRmsd = f.p.cutoff; o.plddtMin = f.p.confidence;
  af3red::History h(o, l);
  for (const auto& seed : f.seeds()) h.finishSeed(seed.xyz, seed.confidence);
  ri::require(h.accepted == expected.accepted && h.layout.selected == expected.layout.selected &&
              h.layout.chain == expected.layout.chain && h.firstSamples == expected.firstSamples,
              "driver bias history masks/admission match independent lifecycle");
  std::vector<float> coordinates;
  for (const auto& ca : expected.history)
    coordinates.insert(coordinates.end(), ca.begin(), ca.end());
  ri::require(h.coordinates == coordinates, "driver bias history contains independent CA coordinates");
  return h;
}

struct DriverTrace {
  std::vector<float> schedule, initial, answer;
  std::vector<cst::Frame> frames;
};

DriverTrace tracedBiasDriver(af3compat::Key root, int samples, const std::vector<float>& mask,
                            int steps, const std::string& dir, af3red::DeviceBias& red) {
  DriverTrace out;
  const auto schedule = cst::levels(steps);
  const std::size_t total = std::size_t(samples) * mask.size() * 3;
  const uint64_t label = (uint64_t(root.a) << 32) | root.b;
  const int group = 19;
  NS = samples;
  float* fixtureMask = scratch<float>("fixture.mask", mask.size());
  float* fixtureOut = scratch<float>("fixture.out", total);
  CK(cudaMemcpyAsync(fixtureMask, mask.data(), mask.size() * sizeof(float),
                     cudaMemcpyHostToDevice, STREAM));
  int calls = 0, levelCalls = 0;
  const auto denoise = [&](const float* noisy, float hat, const float* deviceHat) {
    ri::require(calls < steps, "bias driver denoiser call bound");
    ri::require(hat == cst::step(schedule[calls], schedule[calls + 1]).hat,
                "bias driver denoiser host tHat");
    float uploaded = 0;
    CK(cudaMemcpyAsync(&uploaded, deviceHat, sizeof(float), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    ri::require(uploaded == hat, "bias driver denoiser device tHat");
    deterministicDenoiser<<<blocks(total), 256, 0, STREAM>>>(
        noisy, fixtureOut, fixtureMask, deviceHat, mask.size(), total);
    CK(cudaGetLastError());
    ++calls;
    return static_cast<const float*>(fixtureOut);
  };
  const auto onLevels = [&](const std::vector<float>& hats) {
    ++levelCalls;
    ri::require(calls == 0 && hats.size() == std::size_t(steps), "bias driver onLevels order/size");
    for (int i = 0; i < steps; ++i)
      ri::require(hats[i] == cst::step(schedule[i], schedule[i + 1]).hat, "bias driver onLevels tHat");
  };
  const auto before = samplerDownloads;
  out.answer = sampleCompat(steps, std::vector<uint64_t>(samples, label), mask,
                            denoise, onLevels, dir, group, root, &red);
  ri::require(calls == steps && levelCalls == 1, "bias driver callback counts");
  ri::require(samplerDownloads - before == std::size_t(2 + 4 * steps), "bias driver trace downloads");
  const auto words = readWords(tracePath(dir, label, group, "02_keys", 0, "u32"), 2);
  ri::require(words[0] == root.a && words[1] == root.b, "bias driver exact initial diffusionKey");
  out.schedule = readFloats(tracePath(dir, label, group, "03_levels", 0, "f32"), steps + 1);
  cst::close(out.schedule, schedule, "bias driver schedule", 0.f, 0.f);
  out.initial = readFloats(tracePath(dir, label, group, "04_initial", 0, "f32"), total);
  for (int i = 0; i < steps; ++i) {
    cst::Frame f;
    std::vector<float>* arrays[] = {&f.augmented, &f.noisy, &f.denoised, &f.updated};
    const char* stages[] = {"05_augmented", "06_noisy", "07_denoised", "08_updated"};
    for (int stage = 0; stage < 4; ++stage)
      *arrays[stage] = readFloats(tracePath(dir, label, group, stages[stage], i + 1, "f32"), total);
    out.frames.push_back(std::move(f));
  }
  ri::require(out.answer == out.frames.back().updated, "bias driver final equals last updated trace");
  const auto count = std::distance(std::filesystem::directory_iterator(dir),
                                   std::filesystem::directory_iterator());
  ri::require(count == 3 + 4 * steps, "bias driver exact trace file count");
  return out;
}

// One float32 ULP is an explicit final-store/FMA rounding allowance, NOT a
// relative tolerance on the large baseline. The signed force check otherwise
// has a fixed 1e-5 absolute + 3e-5 relative-to-displacement error budget.
double floatUlp(float x) {
  return std::max(std::abs(double(std::nextafter(x, std::numeric_limits<float>::infinity())) - x),
                  std::abs(double(x) - std::nextafter(x, -std::numeric_limits<float>::infinity())));
}

void checkBiasTrace(const DriverTrace& trace, af3compat::Key root, int samples,
                    const ri::State& state, bool active, const std::string& name) {
  const std::size_t stride = state.layout.stride(), atoms = stride / 3;
  const auto& mask = state.layout.live;
  auto previous = trace.initial;
  cst::close(previous, cst::initial(root, samples, atoms, trace.schedule.front()),
             name + " initial", .004f, 8.e-5f);
  std::vector<af3compat::Key> keys(samples);
  for (int s = 0; s < samples; ++s)
    keys[s] = af3compat::split(af3compat::split(root, 0), s);
  double worstDelta = 0;
  std::size_t coordinates = 0, masked = 0, signs = 0;
  int activeSteps = 0;
  for (std::size_t step = 0; step < trace.frames.size(); ++step) {
    const auto p = cst::step(trace.schedule[step], trace.schedule[step + 1]);
    const auto& f = trace.frames[step];
    const auto expectedStages = cst::advance(previous, mask, keys, p);
    const std::string tag = name + "/step=" + std::to_string(step + 1);
    cst::close(f.augmented, expectedStages.augmented, tag + " augmented", .004f, 8.e-5f);
    cst::close(f.noisy, expectedStages.noisy, tag + " noisy", .004f, 8.e-5f);
    cst::close(f.denoised, cst::denoise(f.noisy, mask, p.hat),
               tag + " denoised from actual noisy", 2.e-5f, 2.e-6f);
    const double noise = trace.schedule[step + 1];  // NOT current level or tHat.
    const bool force = active && noise > state.p.tmin;
    if (force) ++activeSteps;
    int positive = 0, negative = 0, nonCaChanged = 0;
    for (int sample = 0; sample < samples; ++sample) {
      const auto ca = ri::gather(state.layout, f.noisy.data() + sample * stride);
      // Independent Newton polar fit: full-rank covariances only, no native
      // SVD fallback. Every active sample/history pair is checked by the oracle.
      const auto gradient = ri::gradient(state, ca, noise);
      double norm = 0;
      for (const auto& v : gradient) for (double x : v) norm += x * x;
      ri::require(force ? norm > 1e-12 : norm == 0, tag + ": per-sample active force");
      for (std::size_t atom = 0; atom < atoms; ++atom) for (int d = 0; d < 3; ++d) {
        const std::size_t i = sample * stride + atom * 3 + d;
        const int token = static_cast<int>(atom / state.layout.dense);
        // Rebuild only the Euler baseline from EXACT actual stage-06/07 arrays;
        // no accumulated host trajectory and no production gradient expected.
        const float baseline = cst::plus(f.noisy[i], cst::times(p.signedStep,
            cst::over(cst::minus(f.noisy[i], f.denoised[i]), p.hat)));
        const double displacement = mask[atom] > 0 ? p.signedStep * gradient[token][d] : 0;
        const double delta = double(f.updated[i]) - baseline;
        const double rounding = std::max(floatUlp(baseline), floatUlp(f.updated[i]));
        const double atol = 1e-5 + rounding;
        const std::string coordinate = tag + "/coordinate=" + std::to_string(i);
        ri::near(f.updated[i], double(baseline) + displacement,
                 atol + 3e-5 * std::abs(displacement), 0, coordinate + " updated");
        ri::near(delta, displacement, atol, 3e-5, coordinate + " signed displacement");
        worstDelta = std::max(worstDelta, std::abs(delta - displacement));
        ++coordinates;
        if (!force || !(mask[atom] > 0) || !state.layout.chain[token]) {
          ri::require(!std::memcmp(&f.updated[i], &baseline, sizeof(float)),
                      coordinate + " inactive/masked bit-exact Euler control");
          if (!(mask[atom] > 0)) ++masked;
        }
        if (std::abs(displacement) > 8 * (atol + 3e-5 * std::abs(displacement))) {
          ri::require(delta * displacement > 0, coordinate + " resolvable force sign");
          ++signs;
          if (delta > 0) ++positive; else ++negative;
          if (static_cast<int>(atom) != state.layout.slots[token]) ++nonCaChanged;
        }
      }
    }
    if (force)
      ri::require(positive > 0 && negative > 0 && nonCaChanged > 0,
                  tag + ": both signs and live non-CA displacement above rounding");
    previous = f.updated;  // Reset to actual GPU state at every step.
  }
  ri::require(masked > 0, name + ": nonvacuous masked controls");
  ri::require(active ? activeSteps == 6 && signs > 0 : activeSteps == 0,
              name + ": six active steps and two exact tmin-gated steps, or disabled");
  std::cout << "PASS " << name << ": " << coordinates
            << " coordinates + signed displacements, " << masked
            << " masked exact controls; max signed delta error " << worstDelta << '\n';
}

void activeBiasTrajectories() {
  constexpr int samples = 3, steps = 8;
  for (int dense : {7, 24}) {
    ri::Fixture fixture(dense);
    // Initial noisy coordinates are O(1e4). A model-scale narrow Gaussian
    // would underflow and silently turn this driver-hook regression into no-op.
    fixture.p.sigma = 2048; fixture.p.weight = 83; fixture.p.tmin = 2;
    const auto state = fixture.state();
    ri::require(std::count(state.layout.selected.begin(), state.layout.selected.end(), 1) >= 6,
                "active driver fixture has at least six selected CAs");
    auto history = biasHistory(fixture, state);
    ri::require(history.accepted == std::vector<unsigned char>({1, 1, 0, 1}),
                "active driver has realistic accepted/rejected multi-seed history");
    const auto root = af3compat::seedKey(81273 + dense);
    // Keep all RAII directories alive together: SAME key/labels/group, but
    // active, disabled, and repeat traces cannot overwrite one another.
    TempDir activeDir(true), disabledDir(true), repeatDir(true);
    ri::require(activeDir.path != disabledDir.path && activeDir.path != repeatDir.path &&
                disabledDir.path != repeatDir.path, "bias driver distinct trace directories");
    af3red::DeviceBias red(history, samples, STREAM);
    ri::require(red.histories() == 3, "active driver uploads three accepted histories");
    const auto active = tracedBiasDriver(root, samples, state.layout.live, steps, activeDir.path, red);
    ri::require(red.appliedSteps() == 6, "actual driver invokes bias at next noise > tmin only");
    const std::string tag = "active driver dense=" + std::to_string(dense);
    checkBiasTrace(active, root, samples, state, true, tag);

    auto disabledState = state;
    disabledState.p.enabled = false;
    auto disabledHistory = history;
    disabledHistory.options.enabled = false;
    af3red::DeviceBias off(disabledHistory, samples, STREAM);
    const auto disabled = tracedBiasDriver(root, samples, state.layout.live, steps, disabledDir.path, off);
    ri::require(off.histories() == 0 && off.appliedSteps() == 0, "disabled driver performs no bias work");
    checkBiasTrace(disabled, root, samples, disabledState, false, tag + "/disabled");
    cst::close(disabled.answer, cst::reference(root, samples, state.layout.live, steps).frames.back().updated,
               tag + "/disabled final", 2.e-4f, 8.e-5f);
    ri::require(active.initial == disabled.initial &&
                active.frames.front().augmented == disabled.frames.front().augmented &&
                active.frames.front().noisy == disabled.frames.front().noisy &&
                active.frames.front().denoised == disabled.frames.front().denoised,
                "active/disabled identical keys give identical pre-hook first stages");
    ri::require(active.frames.front().updated != disabled.frames.front().updated &&
                active.answer != disabled.answer, "actual biased first update AND final output differ from bias-off");
    af3red::DeviceBias repeatedRed(history, samples, STREAM);
    const auto repeat = tracedBiasDriver(root, samples, state.layout.live, steps, repeatDir.path, repeatedRed);
    ri::require(repeatedRed.appliedSteps() == 6 && repeat.answer == active.answer &&
                repeat.schedule == active.schedule && repeat.initial == active.initial,
                "active driver repeat exact output/initial/schedule");
    for (int step = 0; step < steps; ++step) {
      const auto& a = active.frames[step];
      const auto& r = repeat.frames[step];
      ri::require(a.augmented == r.augmented && a.noisy == r.noisy &&
                  a.denoised == r.denoised && a.updated == r.updated,
                  tag + "/repeat exact every stage, step=" + std::to_string(step + 1));
    }
  }
}

void validateDriverInputs() {
  const auto denoise = [](const float* x, float, const float*) { return x; };
  const auto root = af3compat::seedKey(1);
  NS = 1;
  cst::rejects([&] { sampleCompat(0, {1}, {1.f}, denoise, {}, "", 0, root, nullptr); }, "driver steps");
  cst::rejects([&] { sampleCompat(1, {}, {1.f}, denoise, {}, "", 0, root, nullptr); }, "driver empty seeds");
  cst::rejects([&] { sampleCompat(1, {1, 1}, {1.f}, denoise, {}, "", 0, root, nullptr); }, "driver NS");
  cst::rejects([&] { sampleCompat(1, {1}, {}, denoise, {}, "", 0, root, nullptr); }, "driver empty atoms");
  cst::rejects([&] { sampleCompat(1, {1}, {-1.f}, denoise, {}, "", 0, root, nullptr); }, "driver negative mask");
  cst::rejects([&] {
    sampleCompat(1, {1}, {std::numeric_limits<float>::quiet_NaN()}, denoise, {}, "", 0, root, nullptr);
  }, "driver nonfinite mask");
  cst::rejects([&] { sampleCompat(1, {1}, {1.f}, {}, {}, "", 0, root, nullptr); }, "driver null denoiser");
  cst::rejects([&] { sampleCompat(1, {1}, {1.f}, denoise, {}, "", -1, root, nullptr); }, "driver trace group");
}

void gpuInvariants() {
  const auto root = af3compat::seedKey(1117);
  const auto mask = cst::mask(24, 1);
  const auto one = runGpu(root, 1, mask, 24, true);
  const auto three = runGpu(root, 3, mask, 24, true);
  cst::require(std::equal(one.begin(), one.end(), three.begin()), "GPU first-sample batch invariance");
  cst::require(!std::equal(one.begin(), one.end(), three.begin() + one.size()), "GPU distinct sample streams");
  cst::require(three == runGpu(root, 3, mask, 24, false), "trace has no effect on trajectory");
  const std::vector<uint64_t> seeds = {0, 17, (uint64_t(1) << 32) + 17};
  std::vector<std::vector<float>> forward;
  for (uint64_t seed : seeds)
    forward.push_back(runGpu(af3compat::seedKey(seed), 3, mask, 7, false));
  for (std::size_t i = seeds.size(); i-- > 0;)
    cst::require(forward[i] == runGpu(af3compat::seedKey(seeds[i]), 3, mask, 7, false),
                 "GPU seed-order independence");
  cst::require(forward[0] != forward[1] && forward[1] != forward[2], "GPU different-seed trajectories");
  // A real DeviceBias with active options but no historical structures must
  // leave the baseline unchanged. Nonzero driver forces are independently
  // validated separately by activeBiasTrajectories(), not by this no-op check.
  af3red::Options options;
  options.enabled = true;
  af3red::Layout layout;
  layout.tokens = 4; layout.dense = 24; layout.live = mask;
  af3red::History history(options, layout);
  af3red::DeviceBias red(history, 3, STREAM);
  cst::require(red.histories() == 0, "no-history DeviceBias");
  cst::require(three == runGpu(root, 3, mask, 24, false, &red), "no-history bias is exact no-op");
  cst::require(red.appliedSteps() == 0, "no-history bias applied count");
  // Cross multiple thread blocks and include a partial final block.
  runGpu(root, 3, cst::mask(24, 1, 13), 24, true);
}

void cleanup() {
  for (auto& item : samplerAllocations) {
    CK(cudaFree(item.second.pointer));
    item.second = {};
  }
  samplerAllocations.clear();
  if (STREAM) CK(cudaStreamDestroy(STREAM));
  STREAM = nullptr;
}
}  // namespace

int main() {
  try {
    int count = 0;
    const auto available = cudaGetDeviceCount(&count);
    if (available != cudaSuccess || count == 0) {
      std::cerr << "SKIP: no usable CUDA device: " << cudaGetErrorString(available) << '\n';
      return 77;
    }
    CK(cudaStreamCreateWithFlags(&STREAM, cudaStreamNonBlocking));
    cst::testCpu();
    cst::worstError() = 0;
    validateDriverInputs();
    gpuInvariants();
    activeBiasTrajectories();
    int cases = 0;
    for (int dense : {7, 24})
      for (int samples : {1, 3})
        for (int kind = 0; kind < 5; ++kind)
          for (int steps : {1, 3, 7, 24}) {
            runGpu(af3compat::seedKey(9137 + cases), samples, cst::mask(dense, kind), steps, true);
            ++cases;
          }
    CK(cudaStreamSynchronize(STREAM));
    std::cout << "Compatibility sampler CUDA: " << cases
              << " fully traced production-driver trajectories + invariants + 2 active-bias cases"
              << " (each with disabled/repeat traces); max absolute stage error "
              << cst::worstError() << '\n';
    cleanup();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    try { cleanup(); } catch (...) {}
    return 1;
  }
}
