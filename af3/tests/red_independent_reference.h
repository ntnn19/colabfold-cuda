// Added by Biomni
// Independent mathematical tests of AF3-ReD bias.py by Jun Ohnuki and
// Kei-ichi Okazaki. Adaptation under CC BY-NC-SA 4.0; see RED_NOTICE.md and
// RED_LICENSE. No model parameters or framework/runtime dependencies.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace red_independent {

using V = std::array<double, 3>;
using M = std::array<V, 3>;

inline std::size_t& checks() { static std::size_t n = 0; return n; }
inline void require(bool ok, const std::string& message) {
    ++checks();
    if (!ok) throw std::runtime_error(message);
}
inline void near(double actual, double expected, double atol, double rtol,
                 const std::string& message) {
    require(std::isfinite(actual) && std::isfinite(expected) &&
            std::abs(actual - expected) <= atol + rtol * std::abs(expected),
            message + ": actual=" + std::to_string(actual) +
            ", expected=" + std::to_string(expected));
}
template<class F> inline void rejects(F action, const std::string& message) {
    bool rejected = false;
    try { action(); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected, message);
}

inline double determinant(const M& a) {
    return a[0][0] * (a[1][1]*a[2][2] - a[1][2]*a[2][1]) -
           a[0][1] * (a[1][0]*a[2][2] - a[1][2]*a[2][0]) +
           a[0][2] * (a[1][0]*a[2][1] - a[1][1]*a[2][0]);
}

// A small general Gauss-Jordan inverse, used only by the polar iteration.
// This does NOT use the native covariance eigensolver, SVD, quaternion fit,
// alignment code, or any library that supplies those algorithms.
inline M inverse(M a) {
    M b{};
    for (int i = 0; i != 3; ++i) b[i][i] = 1;
    for (int c = 0; c != 3; ++c) {
        int pivot = c;
        for (int r = c + 1; r != 3; ++r)
            if (std::abs(a[r][c]) > std::abs(a[pivot][c])) pivot = r;
        if (!(std::abs(a[pivot][c]) > 1e-14))
            throw std::runtime_error("independent oracle requires full-rank covariance");
        std::swap(a[c], a[pivot]); std::swap(b[c], b[pivot]);
        const double diagonal = a[c][c];
        for (int j = 0; j != 3; ++j) { a[c][j] /= diagonal; b[c][j] /= diagonal; }
        for (int r = 0; r != 3; ++r) if (r != c) {
            const double factor = a[r][c];
            for (int j = 0; j != 3; ++j) {
                a[r][j] -= factor * a[c][j];
                b[r][j] -= factor * b[c][j];
            }
        }
    }
    return b;
}

// Newton's matrix polar decomposition Q <- (Q + Q^{-T})/2.
// The unique polar factor of a full-rank cross moment is the O(3) optimum.
// In particular, determinant(Q) can be -1: NO SO(3) determinant correction.
// Singular/nearly singular fits are deliberately outside this oracle's scope.
inline M orthogonalPolar(M q) {
    double norm = 0;
    for (const auto& row : q) for (double x : row) norm += x*x;
    if (!(norm > 0) || !std::isfinite(norm))
        throw std::runtime_error("invalid independent cross moment");
    norm = std::sqrt(norm);
    for (auto& row : q) for (double& x : row) x /= norm;
    bool converged = false;
    for (int iteration = 0; iteration != 80; ++iteration) {
        const M inv = inverse(q);
        M next{};
        double change = 0;
        for (int i = 0; i != 3; ++i) for (int j = 0; j != 3; ++j) {
            next[i][j] = .5 * (q[i][j] + inv[j][i]);
            change = std::max(change, std::abs(next[i][j] - q[i][j]));
        }
        q = next;
        if (change < 2e-14) { converged = true; break; }
    }
    require(converged, "independent polar iteration converged");
    for (int i = 0; i != 3; ++i) for (int j = 0; j != 3; ++j) {
        double dot = 0;
        for (int k = 0; k != 3; ++k) dot += q[k][i]*q[k][j];
        near(dot, i == j ? 1 : 0, 2e-12, 0, "independent orthogonality");
    }
    return q;
}

struct Fit {
    M rotation{};                       // Column-vector reference -> current.
    std::vector<V> residual;
    double msd = 0;
    int count = 0;
};

inline Fit align(const std::vector<float>& current, const std::vector<float>& reference,
                 const std::vector<unsigned char>& selected) {
    require(current.size() == selected.size()*3 && reference.size() == current.size(),
            "independent alignment dimensions");
    Fit answer;
    V xbar{}, ybar{};
    for (std::size_t t = 0; t < selected.size(); ++t) if (selected[t]) {
        ++answer.count;
        for (int k = 0; k != 3; ++k) {
            require(std::isfinite(current[3*t+k]) && std::isfinite(reference[3*t+k]),
                    "finite independent selected coordinates");
            xbar[k] += current[3*t+k]; ybar[k] += reference[3*t+k];
        }
    }
    require(answer.count >= 4, "oracle fixture needs at least four noncoplanar CAs");
    for (int k = 0; k != 3; ++k) { xbar[k] /= answer.count; ybar[k] /= answer.count; }
    M cross{};
    for (std::size_t t = 0; t < selected.size(); ++t) if (selected[t])
        for (int i = 0; i != 3; ++i) for (int j = 0; j != 3; ++j)
            cross[i][j] += (current[3*t+i]-xbar[i])*(reference[3*t+j]-ybar[j]);
    answer.rotation = orthogonalPolar(cross);
    answer.residual.resize(selected.size(), V{});
    for (std::size_t t = 0; t < selected.size(); ++t) if (selected[t])
        for (int i = 0; i != 3; ++i) {
            double fitted = xbar[i];
            for (int j = 0; j != 3; ++j)
                fitted += answer.rotation[i][j]*(reference[3*t+j]-ybar[j]);
            const double d = current[3*t+i] - fitted;
            answer.residual[t][i] = d;
            answer.msd += d*d;
        }
    answer.msd /= answer.count;
    return answer;
}

struct Layout {
    int tokens = 0, dense = 0;
    std::vector<int> slots, chain;
    std::vector<unsigned char> selected;
    std::vector<float> live;
    std::size_t stride() const { return std::size_t(tokens)*dense*3; }
};
struct Parameters {
    bool enabled = true, restrict = true;
    int smooth = 2;
    double weight = 83, sigma = 1.4, tmin = 2, cutoff = .045, confidence = 60;
};
struct Seed {
    std::vector<float> xyz;
    std::vector<std::vector<float>> confidence;
};
struct State {
    Layout layout;
    Parameters p;
    std::vector<std::vector<float>> history;
    std::vector<unsigned char> accepted;
    int firstSamples = 0;
};

inline std::vector<float> gather(const Layout& l, const float* xyz) {
    std::vector<float> ca(std::size_t(l.tokens)*3, 0);
    for (int t = 0; t < l.tokens; ++t) if (l.slots[t] >= 0)
        for (int k = 0; k != 3; ++k) {
            const float value = xyz[std::size_t(l.slots[t])*3+k];
            require(std::isfinite(value), "independent gather finite CA");
            ca[3*t+k] = value;
        }
    return ca;
}

inline bool admit(const State& s, const std::vector<float>& ca) {
    if (!s.p.restrict) return true;
    if (s.history.empty()) return 0 < s.p.cutoff;
    // The source compares only against FIRST-seed samples, not all history.
    for (int h = 0; h < s.firstSamples; ++h) {
        const double rms = s.accepted[h] ?
            std::sqrt(align(ca, s.history[h], s.layout.selected).msd) : 0;
        if (rms < s.p.cutoff) return true;
    }
    return false;
}

inline void finish(State& s, const Seed& seed) {
    const std::size_t n = seed.confidence.size();
    require(n && seed.xyz.size() == n*s.layout.stride(), "independent seed dimensions");
    std::vector<std::vector<float>> next;
    std::vector<unsigned char> allowed;
    for (std::size_t sample = 0; sample < n; ++sample) {
        next.push_back(gather(s.layout, seed.xyz.data() + sample*s.layout.stride()));
        allowed.push_back(admit(s, next.back()));
    }
    if (s.history.empty()) {
        for (int t = 0; t < s.layout.tokens; ++t) if (s.layout.selected[t]) {
            // Source confidence arrays/scalar cutoff are float32. This small
            // fixture uses exact binary inputs and tests strict mean > cutoff.
            float sum = 0;
            for (const auto& c : seed.confidence) {
                const float value = c.at(s.layout.slots[t]);
                require(std::isfinite(value), "independent finite confidence");
                sum += value;
            }
            if (!(sum/static_cast<float>(n) > static_cast<float>(s.p.confidence))) {
                s.layout.selected[t] = 0; s.layout.chain[t] = 0;
            }
        }
        s.firstSamples = static_cast<int>(n);
    }
    s.history.insert(s.history.end(), next.begin(), next.end());
    s.accepted.insert(s.accepted.end(), allowed.begin(), allowed.end());
}

inline std::vector<V> gradient(const State& s, const std::vector<float>& current, double noise) {
    std::vector<V> g(s.layout.tokens, V{});
    if (!s.p.enabled || !(s.p.weight > 0) || !(noise > s.p.tmin)) return g;
    const double width2 = (s.p.sigma+noise)*(s.p.sigma+noise);
    require(std::isfinite(width2) && width2 > 0, "finite positive Gaussian width");
    for (std::size_t h = 0; h < s.history.size(); ++h) if (s.accepted[h]) {
        const Fit f = align(current, s.history[h], s.layout.selected);
        const double coefficient = -s.p.weight*std::exp(-f.msd/(2*width2)) /
                                   (f.count*width2);
        // Direct pairwise window enumeration, not the native endpoint/clamp
        // algorithm. Zero-chain entries are excluded from BOTH sums and counts;
        // same-chain residues across a confidence gap remain valid neighbors.
        for (int t = 0; t < s.layout.tokens; ++t) if (s.layout.chain[t] != 0) {
            V mean{}; int count = 0;
            for (int r = 0; r < s.layout.tokens; ++r)
                if (std::abs(t-r) <= s.p.smooth && s.layout.chain[r] == s.layout.chain[t]) {
                    ++count;
                    for (int k = 0; k != 3; ++k) mean[k] += f.residual[r][k];
                }
            require(count > 0, "independent smoothing denominator");
            for (int k = 0; k != 3; ++k) g[t][k] += coefficient*mean[k]/count;
        }
    }
    return g;
}

struct Fixture {
    Layout initial;
    Parameters p;
    explicit Fixture(int dense, int tokens = 17) {
        initial.tokens = tokens; initial.dense = dense;
        initial.slots.resize(tokens); initial.chain.resize(tokens);
        initial.selected.assign(tokens, 1);
        initial.live.resize(std::size_t(tokens)*dense);
        for (int t = 0; t < tokens; ++t) {
            const int aCA = (5*t+1)%dense;
            initial.slots[t] = t*dense+aCA;
            initial.chain[t] = t < tokens/2 ? 2 : 27;
            for (int a = 0; a < dense; ++a)
                initial.live[t*dense+a] = ((a+t)%5 == 0 ? 0.f : 1.f);
            initial.live[initial.slots[t]] = 1;
        }
        initial.slots[tokens-2] = -1;   // No CA, but live non-CA atoms.
        initial.selected[tokens-2] = initial.selected[tokens-1] = 0;
        initial.chain[tokens-2] = initial.chain[tokens-1] = 0;
    }
    std::vector<float> full(double shape, int sample, bool reflected = false) const {
        std::vector<float> x(initial.stride());
        for (int t = 0; t < initial.tokens; ++t) {
            const V ca{{shape*(1.7*std::cos(.51*t)+.19*t) + .23*sample*std::sin(.37*t),
                        shape*(2.1*std::sin(.67*t)-.07*t) - .17*sample*std::cos(.23*t),
                        shape*(1.3*std::cos(.31*t)+.11*t) + .29*sample*std::sin(.79*t)}};
            for (int a = 0; a < initial.dense; ++a) for (int k = 0; k != 3; ++k) {
                const int slot = t*initial.dense+a;
                const double offset = slot == initial.slots[t] ? 0 : .09*(a+1)*(k+1);
                double value = ca[k] + offset + (k-1)*sample*.7;
                if (reflected && k == 0) value = -value + 3;
                x[std::size_t(slot)*3+k] = static_cast<float>(value);
            }
        }
        return x;
    }
    std::vector<Seed> seeds(bool reflected = false) const {
        Seed first;
        first.xyz = full(1, 0, reflected);
        const auto second = full(1.12, 1, reflected);
        first.xyz.insert(first.xyz.end(), second.begin(), second.end());
        std::vector<float> c(initial.stride()/3, 90), d = c;
        c[initial.slots[3]] = 20; d[initial.slots[3]] = 100;  // Mean == 60: OFF.
        c[initial.slots[5]] = 100; d[initial.slots[5]] = 22;  // Mean == 61: ON.
        first.confidence = {c, d};
        // Later confidence must not change the frozen first-seed mask.
        const std::vector<float> low(c.size(), 0);
        return {first, {full(6, 8, reflected), {low}}, {full(1, 0, reflected), {low}}};
    }
    State state(bool reflected = false) const {
        State s; s.layout = initial; s.p = p;
        for (const auto& seed : seeds(reflected)) finish(s, seed);
        require(s.accepted == std::vector<unsigned char>({1, 1, 0, 1}),
                "independent fixture mixed accepted/rejected histories");
        require(!s.layout.selected[3] && s.layout.selected[5], "confidence strict boundary");
        return s;
    }
    std::vector<float> noisy(int samples, int repeat = 0) const {
        std::vector<float> result;
        for (int s = 0; s < samples; ++s) {
            const auto one = full(.67 + .32*s + .11*repeat, s+3+repeat);
            result.insert(result.end(), one.begin(), one.end());
        }
        return result;
    }
    std::vector<float> baseline(int samples) const {
        // Deliberately unrelated to noisy/CA input, so applying to the wrong
        // sampler buffer or gathering from "answer" cannot accidentally pass.
        std::vector<float> result(initial.stride()*samples);
        for (std::size_t i = 0; i < result.size(); ++i)
            result[i] = static_cast<float>(.013*(i%67)-.4);
        return result;
    }
};

}  // namespace red_independent
