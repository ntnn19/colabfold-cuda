// Added by Biomni
// AF3-ReD bias.py by Jun Ohnuki and Kei-ichi Okazaki; mathematical adaptation
// under CC BY-NC-SA 4.0. See RED_NOTICE.md and RED_LICENSE.
// Standalone C++ only. This is NOT a vanilla-framework parity claim.
#include "red_independent_reference.h"
#include "../src/red_state.h"

namespace ri = red_independent;

namespace {
af3red::Layout nativeLayout(const ri::Layout& l) {
    af3red::Layout n;
    n.tokens=l.tokens; n.dense=l.dense; n.caSlot=l.slots;
    n.chain=l.chain; n.selected=l.selected; n.live=l.live;
    return n;
}
af3red::Options nativeOptions(const ri::Parameters& p) {
    af3red::Options o;
    o.enabled=p.enabled; o.weight=p.weight; o.sigma=p.sigma; o.tmin=p.tmin;
    o.smooth=p.smooth; o.restrict=p.restrict; o.cutRmsd=p.cutoff; o.plddtMin=p.confidence;
    return o;
}
af3red::History nativeState(const ri::Fixture& f, bool reflected) {
    af3red::History h(nativeOptions(f.p), nativeLayout(f.initial));
    for (const auto& seed : f.seeds(reflected)) h.finishSeed(seed.xyz, seed.confidence);
    return h;
}
void sameState(const af3red::History& h, const ri::State& s) {
    ri::require(h.accepted == s.accepted && h.firstSamples == s.firstSamples,
                "history admission and first sample count");
    ri::require(h.layout.selected == s.layout.selected && h.layout.chain == s.layout.chain,
                "frozen confidence/chain masks");
    ri::require(h.coordinates.size() == s.history.size()*s.layout.tokens*3, "history length");
    for (std::size_t a=0; a<s.history.size(); ++a)
        for (std::size_t i=0; i<s.history[a].size(); ++i)
            ri::near(h.coordinates[a*s.history[a].size()+i], s.history[a][i], 0, 0, "CA history");
}

// Only this actual-result path calls native math. All expected results are
// calculated by the independent header or closed-form equations below.
void compareGradient(const af3red::History& h, const ri::State& s,
                     const std::vector<float>& ca, double noise, bool nonzero) {
    const auto expected = ri::gradient(s, ca, noise);
    std::vector<float> actual(std::size_t(s.layout.tokens)*3,
                              std::numeric_limits<float>::quiet_NaN());
    if (h.options.active())
        af3red::gradientCpu(ca.data(), h.coordinates.data(), h.accepted.data(),
            static_cast<int>(h.accepted.size()), h.layout.selected.data(), h.layout.chain.data(),
            h.layout.tokens, h.options.smooth, h.options.sigma, h.options.weight, noise,
            h.options.tmin, actual.data());
    else std::fill(actual.begin(), actual.end(), 0);
    double norm=0;
    for (int t=0; t<s.layout.tokens; ++t) for (int k=0; k<3; ++k) {
        // Native gradients accumulate float contributions; the oracle is double.
        ri::near(actual[3*t+k], expected[t][k], 2e-6, 1e-5, "independent/native CPU gradient");
        norm += expected[t][k]*expected[t][k];
        if (!s.layout.chain[t]) ri::require(actual[3*t+k] == 0, "masked CPU gradient exactly zero");
    }
    ri::require(nonzero ? norm>1e-5 : norm==0, "nonvacuous/zero CPU expectation");
}

std::vector<float> axisPoints(float scale=1, bool unit=false) {
    std::vector<float> x(18, 0);
    for (int axis=0; axis<3; ++axis) {
        const float a = scale*(unit ? 1 : axis+1);
        x[(2*axis)*3+axis]=a; x[(2*axis+1)*3+axis]=-a;
    }
    return x;
}
std::vector<float> rigid(std::vector<float> x, bool reflect) {
    for (std::size_t i=0; i<x.size(); i+=3) {
        // An exactly representable rotation, optional reflection, translation.
        const float a=x[i], b=x[i+1], c=x[i+2];
        x[i]=(reflect ? -b : b)+4; x[i+1]=-a-2; x[i+2]=c+1;
    }
    return x;
}
ri::State analyticState(const std::vector<float>& reference) {
    ri::State s;
    s.layout.tokens=6; s.layout.dense=1;
    s.layout.selected.assign(6, 1); s.layout.chain.assign(6, 1);
    s.layout.live.assign(6, 1); s.layout.slots={0,1,2,3,4,5};
    s.p.smooth=0; s.p.restrict=false;
    s.history={reference}; s.accepted={1}; s.firstSamples=1;
    return s;
}
af3red::History fromState(const ri::State& s) {
    af3red::History h(nativeOptions(s.p), nativeLayout(s.layout));
    for (const auto& xyz : s.history) h.coordinates.insert(h.coordinates.end(), xyz.begin(), xyz.end());
    h.accepted=s.accepted; h.firstSamples=s.firstSamples;
    h.rounds=s.history.empty() ? 0 : 1;
    return h;
}

void analytic() {
    constexpr double noise=3.25;
    for (bool reflection : {false,true}) for (float scale : {.5f,1.f,1.75f}) {
        auto s=analyticState(rigid(axisPoints(), reflection));
        const auto x=axisPoints(scale);
        const auto fit=ri::align(x,s.history[0],s.layout.selected);
        const double msd=(scale-1)*(scale-1)*(14.0/3);
        ri::near(fit.msd,msd,1e-12,1e-12,"known isotropic scale residual");
        ri::near(ri::determinant(fit.rotation),reflection ? -1 : 1,1e-12,0,
                 "O(3), including reflection");
        const auto g=ri::gradient(s,x,noise);
        const double width2=(s.p.sigma+noise)*(s.p.sigma+noise);
        const double factor=-s.p.weight*std::exp(-msd/(2*width2))/(6*width2);
        const auto base=axisPoints();
        for (int t=0; t<6; ++t) for (int k=0; k<3; ++k)
            ri::near(g[t][k],factor*(scale-1)*base[3*t+k],1e-12,1e-12,
                     "closed-form signed Gaussian gradient");
        auto h=fromState(s);
        const auto nativeFit=af3red::fitCa(x.data(),h.coordinates.data(),
                                         h.layout.selected.data(),6);
        ri::near(nativeFit.msd,msd,1e-12,1e-12,"native analytic MSD");
        compareGradient(h,s,x,noise,scale!=1);
        // Histories add; there is no division by the number of accepted samples.
        s.history.push_back(s.history[0]); s.accepted.push_back(1);
        const auto twice=ri::gradient(s,x,noise);
        for (int t=0; t<6; ++t) for (int k=0; k<3; ++k)
            ri::near(twice[t][k],2*g[t][k],1e-12,0,"history sum, not mean");
        compareGradient(fromState(s),s,x,noise,scale!=1);
    }

    // Admission uses strict '<': with unit axes, doubling gives RMSD exactly 1.
    auto s=analyticState(axisPoints(1,true));
    s.history.clear(); s.accepted.clear(); s.firstSamples=0;
    s.p.restrict=true; s.p.cutoff=1;
    auto h=fromState(s);
    ri::Seed first{axisPoints(1,true),{std::vector<float>(6,90)}};
    ri::finish(s,first); h.finishSeed(first.xyz,first.confidence);
    for (const auto& x : {rigid(axisPoints(1,true),true), axisPoints(1.5f,true),
                          axisPoints(2,true)}) {
        ri::require(h.admit(x.data()) == ri::admit(s,x), "independent admission");
    }
    ri::require(h.admit(rigid(axisPoints(1,true),false).data()), "rigid admission");
    ri::require(h.admit(axisPoints(1.5f,true).data()), "near scaled admission");
    ri::require(!h.admit(axisPoints(2,true).data()), "strict RMSD boundary rejection");
    s.p.cutoff=0; s.history.clear(); s.accepted.clear(); s.firstSamples=0;
    h=fromState(s);
    ri::require(!ri::admit(s,first.xyz) && !h.admit(first.xyz.data()), "zero cutoff first seed");
    ri::finish(s,first); h.finishSeed(first.xyz,first.confidence);
    ri::require(!h.accepted[0] && !s.accepted[0], "zero cutoff inactive first sample");
    ri::require(!ri::admit(s,first.xyz) && !h.admit(first.xyz.data()), "zero cutoff masked history");
    s.p.cutoff=.1; h.options.cutRmsd=.1;
    ri::require(ri::admit(s,axisPoints(20,true)) && h.admit(axisPoints(20,true).data()),
                "inactive first history has masked RMSD zero");
}

void fixtures() {
    for (int dense : {7,24,31}) for (bool reflected : {false,true}) {
        const ri::Fixture f(dense,dense==31 ? 47 : 17);
        const auto original=f.state(reflected);
        const auto native=nativeState(f,reflected);
        sameState(native,original);
        const auto xyz=f.noisy(3);
        for (int smooth : {0,2,1000000}) {
            auto s=original; auto h=native;
            s.p.smooth=h.options.smooth=smooth;
            for (int sample=0; sample<3; ++sample) {
                const auto x=ri::gather(f.initial,xyz.data()+sample*f.initial.stride());
                compareGradient(h,s,x,3.5,true);
                compareGradient(h,s,x,s.p.tmin,false);
                compareGradient(h,s,x,std::nextafter(s.p.tmin,0.0),false);
            }
        }
        for (int mode=0; mode<4; ++mode) {
            auto s=original; auto h=native;
            if (mode==0) { s.history.clear(); s.accepted.clear(); h.coordinates.clear(); h.accepted.clear(); }
            if (mode==1) { std::fill(s.accepted.begin(),s.accepted.end(),0);
                          std::fill(h.accepted.begin(),h.accepted.end(),0); }
            if (mode==2) { s.p.enabled=false; h.options.enabled=false; }
            if (mode==3) { s.p.weight=0; h.options.weight=0; }
            compareGradient(h,s,ri::gather(f.initial,xyz.data()),3.5,false);
        }
        // Finite-output checks are in every numerical comparison. Also check
        // explicit rejection of non-finite CA coordinates and first-seed pLDDT.
        auto bad=f.full(1,0);
        bad[std::size_t(f.initial.slots[0])*3]=std::numeric_limits<float>::quiet_NaN();
        ri::rejects([&]{ ri::gather(f.initial,bad.data()); },"oracle rejects NaN CA");
        ri::rejects([&]{ native.gather(bad.data()); },"native rejects NaN CA");
        auto seed=f.seeds()[0];
        seed.confidence[0][f.initial.slots[0]]=std::numeric_limits<float>::infinity();
        ri::State empty; empty.layout=f.initial; empty.p=f.p;
        af3red::History fresh(nativeOptions(f.p),nativeLayout(f.initial));
        ri::rejects([&]{ ri::finish(empty,seed); },"oracle rejects infinite confidence");
        ri::rejects([&]{ fresh.finishSeed(seed.xyz,seed.confidence); },"native rejects infinite confidence");
    }
}
}  // namespace

int main() {
    try {
        analytic(); fixtures();
        std::cout << "PASS independent C++ mathematical oracle: " << ri::checks()
                  << " checks (finite full-rank O(3) fixtures; no framework parity claim)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL independent C++ oracle: " << e.what() << '\n';
        return 1;
    }
}
