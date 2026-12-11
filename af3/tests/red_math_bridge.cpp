// Added by Biomni
// Test-only C ABI; the implementation under test remains in red_math.h.
#include "../src/red_math.h"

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
