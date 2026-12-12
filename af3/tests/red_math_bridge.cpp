// Added by Biomni
// Test-only C ABI; implementations under test remain in red_math.h/red_state.h.
#include "../src/red_state.h"

extern "C" int red_fit(const float* current, const float* reference,
                       const unsigned char* selected, int tokens,
                       double* rotation, double* current_center,
                       double* reference_center, double* msd) {
    const auto fit = af3red::fitCa(current, reference, selected, tokens);
    for (int i = 0; i < 9; ++i) rotation[i] = fit.rotation[i];
    for (int i = 0; i < 3; ++i) {
        current_center[i] = fit.currentCenter[i];
        reference_center[i] = fit.referenceCenter[i];
    }
    *msd = fit.msd;
    return fit.count;
}

extern "C" void red_gradient(const float* current, const float* history,
                             const unsigned char* accepted, int histories,
                             const unsigned char* selected, const int* chain,
                             int tokens, int smooth, double sigma, double weight,
                             double noise, double tmin, float* gradient) {
    af3red::gradientCpu(current, history, accepted, histories, selected, chain,
                       tokens, smooth, sigma, weight, noise, tmin, gradient);
}

// Exercise the actual first-seed confidence filtering and subsequent frozen
// mask, not a separate test implementation of the averaging rule.
extern "C" int red_confidence_masks(const float* plddt, const int* ca_slots,
                                    int rounds, int samples, int tokens, int dense,
                                    double threshold, unsigned char* masks) {
    try {
        af3red::Layout layout;
        layout.tokens=tokens; layout.dense=dense;
        layout.caSlot.assign(ca_slots,ca_slots+tokens);
        layout.chain.assign(tokens,1); layout.selected.assign(tokens,1);
        layout.live.assign((size_t)tokens*dense,1);
        af3red::Options options; options.plddtMin=threshold;
        af3red::History history(options,std::move(layout));
        const size_t atoms=(size_t)tokens*dense;
        const std::vector<float> coordinates((size_t)samples*atoms*3,0);
        for (int r=0;r<rounds;++r) {
            std::vector<std::vector<float>> confidences;
            for (int s=0;s<samples;++s) {
                const float* begin=plddt+((size_t)r*samples+s)*atoms;
                confidences.emplace_back(begin,begin+atoms);
            }
            history.finishSeed(coordinates,confidences);
            std::copy(history.layout.selected.begin(),history.layout.selected.end(),
                      masks+(size_t)r*tokens);
        }
        return 0;
    } catch (const std::exception&) { return -1; }
}
