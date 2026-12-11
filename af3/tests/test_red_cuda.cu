// Added by Biomni
// No weights, network, cuBLAS, or inference binary needed. From the repository root:
// nvcc -std=c++17 -O2 af3/tests/test_red_cuda.cu -o /tmp/test_red_cuda
// /tmp/test_red_cuda
// Optional: compute-sanitizer --tool memcheck /tmp/test_red_cuda
// A missing CUDA device/driver is a FAILURE, not a skipped/passing test.
#include "../src/red_cuda.cuh"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int cases = 0;
size_t checks = 0;

void require(bool ok, const std::string& why) {
    ++checks;
    if (!ok) throw std::runtime_error(why);
}

void checked(cudaError_t error, const char* expression, int line) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(expression) + " at line " +
                                 std::to_string(line) + ": " + cudaGetErrorString(error));
}
#define CUDA_CHECK(expr) checked((expr), #expr, __LINE__)

// Do not mask cleanup failures, including when unwinding another CUDA error.
void cleanup(cudaError_t error) noexcept {
    if (error != cudaSuccess) {
        std::cerr << "CUDA cleanup failed: " << cudaGetErrorString(error) << '\n';
        std::abort();
    }
}

struct Stream {
    cudaStream_t value = nullptr;
    Stream() { CUDA_CHECK(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cleanup(cudaStreamDestroy(value)); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

struct Buffer {
    float* value = nullptr;
    explicit Buffer(size_t count) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&value), count * sizeof(float)));
    }
    ~Buffer() { cleanup(cudaFree(value)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Transform {
    double scale = 1;
    bool rotate = false;
    double shift[3] = {0, 0, 0};

    std::vector<float> operator()(std::vector<float> xyz) const {
        for (size_t i = 0; i < xyz.size(); i += 3) {
            double x = xyz[i], y = xyz[i + 1], z = xyz[i + 2];
            if (rotate) {
                // Two proper rotations, not just an axis permutation/reflection.
                const double a = .6 * x - .8 * y, b = .8 * x + .6 * y;
                x = a; y = .8 * b - .6 * z; z = .6 * b + .8 * z;
            }
            xyz[i] = static_cast<float>(scale * x + shift[0]);
            xyz[i + 1] = static_cast<float>(scale * y + shift[1]);
            xyz[i + 2] = static_cast<float>(scale * z + shift[2]);
        }
        return xyz;
    }
};

struct Fixture {
    int tokens, dense;
    af3red::Layout layout;

    explicit Fixture(int d, int n = 13) : tokens(n), dense(d) {
        layout.tokens = n; layout.dense = d;
        layout.caSlot.resize(n);
        layout.chain.resize(n);
        layout.selected.assign(n, 1);
        layout.live.resize(static_cast<size_t>(n) * d);
        for (int t = 0; t < n; ++t) {
            const int ca = (t * 3 + d - 1) % d;
            layout.caSlot[t] = t * d + ca; // Absolute slot; deliberately not always atom zero.
            layout.chain[t] = t < n / 2 ? 2 : 27; // B and AA, with a smoothing boundary.
            for (int a = 0; a < d; ++a)
                layout.live[t * d + a] = ((a + 2 * t) % 4 != 0) ? 1.f : 0.f;
            layout.live[t * d + ca] = 1;
        }
        // A missing CA and a live, excluded token exercise zero gathers/masked broadcasts.
        layout.caSlot[n - 2] = -1;
        layout.selected[n - 2] = layout.selected[n - 1] = 0;
        layout.chain[n - 2] = layout.chain[n - 1] = 0;
        if (d == 1) layout.live[n - 2] = 0;
    }

    size_t stride() const { return static_cast<size_t>(tokens) * dense * 3; }

    std::vector<float> full(double shape, int sample) const {
        std::vector<float> xyz(stride());
        for (int t = 0; t < tokens; ++t) {
            const double ca[3] = {
                shape * (2.3 * std::cos(.7 * t) + .2 * t) + .27 * sample * std::sin(.43 * t),
                shape * (1.8 * std::sin(.7 * t) + .03 * t) - .19 * sample * std::cos(.29 * t),
                shape * (.8 * std::sin(.31 * t) + .15 * t) + .31 * sample * std::sin(.53 * t)};
            for (int a = 0; a < dense; ++a) for (int k = 0; k < 3; ++k) {
                const int slot = t * dense + a;
                const double offset = slot == layout.caSlot[t] ? 0 : .17 * (a + 1) * (k + 1);
                xyz[slot * 3 + k] = static_cast<float>(ca[k] + offset + sample * (k - 1) * 2.1);
            }
        }
        return xyz;
    }

    af3red::History history(int mode = 0, const Transform& transform = Transform()) const {
        // mode 0: two accepted and one rejected; 1: empty; 2: all rejected.
        af3red::Options o;
        o.enabled = true; o.weight = 75; o.sigma = 1.25; o.tmin = 2;
        o.smooth = 2; o.restrict = true; o.cutRmsd = mode == 2 ? 0 : .02;
        af3red::History h(o, layout);
        if (mode == 1) return h;
        auto first = transform(full(1, 0)), second = transform(full(1.07, 1));
        first.insert(first.end(), second.begin(), second.end());
        std::vector<float> p0(static_cast<size_t>(tokens) * dense, 90), p1 = p0;
        p0[layout.caSlot[3]] = 20; p1[layout.caSlot[3]] = 100; // Mean == cutoff: excluded.
        h.finishSeed(first, {p0, p1}); // Full xyz and confidence batch; no hand-filled CA history.
        require(h.rounds == 1 && h.firstSamples == 2, "first seed completed as one batch");
        require(!h.layout.selected[3] && !h.layout.chain[3], "first-seed confidence mask");
        require(h.accepted[0] == (mode != 2) && h.accepted[1] == (mode != 2),
                "first-seed admission");
        if (mode == 0) {
            h.finishSeed(transform(full(5, 4)), {p0});
            require(h.accepted.size() == 3 && !h.accepted.back(), "far history rejected");
        }
        return h;
    }

    std::vector<float> noisy(int samples, const Transform& transform = Transform()) const {
        std::vector<float> result;
        for (int s = 0; s < samples; ++s) {
            auto x = transform(full(.72 + .41 * s, s + 2));
            result.insert(result.end(), x.begin(), x.end());
        }
        return result;
    }

    std::vector<float> baseline(const std::vector<float>& noisy, int samples,
                                double nextNoise, double tHat, double stepScale,
                                const Transform& transform = Transform()) const {
        auto answer = noisy;
        const float timestep = static_cast<float>(stepScale * (nextNoise - tHat));
        for (int s = 0; s < samples; ++s) {
            const auto denoised = transform(full(1.31 - .13 * s, s + 5));
            for (size_t j = 0; j < stride(); ++j) {
                const size_t i = static_cast<size_t>(s) * stride() + j;
                // An already Euler-updated answer, NOT the denoised prediction or CA input.
                answer[i] += timestep * (noisy[i] - denoised[j]) / static_cast<float>(tHat);
            }
        }
        return answer;
    }
};

std::vector<float> runCase(const std::string& name, const af3red::History& h, int samples,
                          const std::vector<float>& noisy, const std::vector<float>& baseline,
                          double nextNoise, double tHat, double stepScale, bool exact,
                          cudaStream_t stream) {
    const auto& l = h.layout;
    const size_t atoms = static_cast<size_t>(l.tokens) * l.dense, stride = atoms * 3;
    require(samples >= 2 && noisy.size() == stride * samples && baseline.size() == noisy.size(),
            name + ": complete within-seed batches");
    const double timestep = stepScale * (nextNoise - tHat);
    auto expected = baseline;
    std::vector<std::vector<float>> gradients(samples, std::vector<float>(l.tokens * 3, 0));
    for (int s = 0; s < samples; ++s) {
        // EACH sample's OWN noisy CAs. Never use baseline/denoised or sample-zero coordinates.
        const auto ca = h.gather(noisy.data() + static_cast<size_t>(s) * stride);
        if (h.options.active())
            af3red::gradientCpu(ca.data(), h.coordinates.data(), h.accepted.data(),
                               static_cast<int>(h.accepted.size()), l.selected.data(),
                               l.chain.data(), l.tokens, h.options.smooth, h.options.sigma,
                               h.options.weight, nextNoise, h.options.tmin, gradients[s].data());
        for (size_t a = 0; a < atoms; ++a) if (l.live[a] > 0)
            for (int k = 0; k < 3; ++k)
                expected[static_cast<size_t>(s) * stride + a * 3 + k] +=
                    static_cast<float>(timestep) * gradients[s][(a / l.dense) * 3 + k];
    }
    Buffer dNoisy(noisy.size()), dAnswer(baseline.size());
    CUDA_CHECK(cudaMemcpyAsync(dNoisy.value, noisy.data(), noisy.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dAnswer.value, baseline.data(), baseline.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    std::vector<float> got(baseline.size()), unchanged(noisy.size());
    {
        af3red::DeviceBias bias(h, samples, stream);
        const int accepted = h.options.active() ?
            static_cast<int>(std::count(h.accepted.begin(), h.accepted.end(), 1)) : 0;
        require(bias.histories() == accepted, name + ": only accepted histories uploaded");
        bias.apply(dNoisy.value, dAnswer.value, nextNoise, timestep);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(got.data(), dAnswer.value, got.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(unchanged.data(), dNoisy.value, noisy.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    CUDA_CHECK(cudaGetLastError());
    require(!std::memcmp(noisy.data(), unchanged.data(), noisy.size() * sizeof(float)),
            name + ": noisy input unchanged");
    if (exact) {
        require(!std::memcmp(got.data(), baseline.data(), got.size() * sizeof(float)),
                name + ": baseline must be bit-exact");
    }
    std::vector<int> changed(samples, 0);
    double maxError = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        require(std::isfinite(got[i]), name + ": non-finite output");
        const size_t slot = (i / 3) % atoms;
        const double error = std::abs(static_cast<double>(got[i]) - expected[i]);
        const double delta = static_cast<double>(expected[i]) - baseline[i];
        // Intermediate kernel differences are float; the CPU oracle accumulates some in double.
        // Also bound UPDATE error, so large baseline coordinates cannot hide a lost bias.
        require(error <= 3e-5 + 5e-6 * std::abs(expected[i]) &&
                error <= 3e-5 + 5e-5 * std::abs(delta),
                name + ": CPU/kernel mismatch at coordinate " + std::to_string(i) +
                " error=" + std::to_string(error));
        maxError = std::max(maxError, error);
        if (!(l.live[slot] > 0) || !l.chain[slot / l.dense])
            require(!std::memcmp(&got[i], &baseline[i], sizeof(float)),
                    name + ": masked/padded atom changed");
        if (std::abs(got[i] - baseline[i]) > 1e-4) ++changed[i / stride];
    }
    if (!exact) {
        for (int s = 0; s < samples; ++s)
            require(changed[s] > 0, name + ": vacuous active sample " + std::to_string(s));
        for (int s = 1; s < samples; ++s) {
            double difference = 0;
            for (int i = 0; i < l.tokens * 3; ++i)
                difference += std::abs(gradients[s][i] - gradients[0][i]);
            require(difference > 1e-3, name + ": sample-specific oracle must differ");
        }
    }
    ++cases;
    std::cout << "PASS " << name << " (max abs CPU error " << maxError << ")\n";
    return got;
}

void suite(cudaStream_t stream) {
    constexpr int samples = 3;
    constexpr double nextNoise = 3.5, tHat = 5.25, stepScale = 1.5;
    for (int dense : {1, 7, 24, 31}) {
        // The largest fixture crosses 256-thread boundaries in gather, differences and add.
        Fixture f(dense, dense == 31 ? 41 : 13);
        const std::string tag = "dense=" + std::to_string(dense);
        auto h = f.history();
        const auto noisy = f.noisy(samples);
        const auto baseline = f.baseline(noisy, samples, nextNoise, tHat, stepScale);
        const auto original = runCase(tag + "/multichain-mixed-history", h, samples, noisy, baseline,
                                      nextNoise, tHat, stepScale, false, stream);
        for (int mode : {1, 2})
            runCase(tag + (mode == 1 ? "/no-history" : "/all-rejected"), f.history(mode),
                    samples, noisy, baseline, nextNoise, tHat, stepScale, true, stream);
        for (double noise : {1.5, h.options.tmin}) {
            const auto answer = f.baseline(noisy, samples, noise, tHat, stepScale);
            runCase(tag + "/cutoff=" + std::to_string(noise), h, samples, noisy, answer,
                    noise, tHat, stepScale, true, stream);
        }
        for (bool zeroWeight : {false, true}) {
            auto off = h;
            if (zeroWeight) off.options.weight = 0;
            else off.options.enabled = false;
            runCase(tag + (zeroWeight ? "/zero-weight" : "/disabled"), off, samples, noisy,
                    baseline, nextNoise, tHat, stepScale, true, stream);
        }
        for (int smooth : {0, 1000000}) {
            auto other = h; other.options.smooth = smooth;
            runCase(tag + "/smooth=" + std::to_string(smooth), other, samples, noisy, baseline,
                    nextNoise, tHat, stepScale, false, stream);
        }
        Transform rigid; rigid.rotate = true;
        rigid.shift[0] = 4; rigid.shift[1] = -3; rigid.shift[2] = 2;
        const auto rigidGot = runCase(tag + "/rotation-translation", f.history(0, rigid), samples,
                                      rigid(noisy), rigid(baseline), nextNoise, tHat, stepScale,
                                      false, stream);
        const auto rigidExpected = rigid(original);
        for (size_t i = 0; i < rigidGot.size(); ++i)
            require(std::abs(rigidGot[i] - rigidExpected[i]) <=
                        8e-5 + 8e-6 * std::abs(rigidExpected[i]),
                    tag + ": rigid-transform equivariance");
        // Scale the geometry but NOT sigma/noise: agreement with the CPU oracle, not a
        // false assertion of scale invariance of a fixed-width Gaussian potential.
        for (double scale : {.25, 3.7}) {
            Transform transform; transform.scale = scale; transform.rotate = true;
            const auto x = f.noisy(samples, transform);
            const auto answer = f.baseline(x, samples, nextNoise, tHat, stepScale, transform);
            runCase(tag + "/geometry-scale=" + std::to_string(scale), f.history(0, transform),
                    samples, x, answer, nextNoise, tHat, stepScale, false, stream);
        }
    }
}
} // namespace

int main() {
    try {
        int count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&count));
        require(count > 0, "no CUDA GPU available (this is not a skip)");
        CUDA_CHECK(cudaSetDevice(0));
        {
            Stream stream;
            suite(stream.value);
            CUDA_CHECK(cudaStreamSynchronize(stream.value));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::cout << "PASS: " << cases << " CUDA cases, " << checks << " checks\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
