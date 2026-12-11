// Added by Biomni
// AF3-ReD numerical port, adapted from Ohnuki & Okazaki's AF3-ReD bias.py.
// This file is provided under CC BY-NC-SA 4.0; see RED_LICENSE and RED_NOTICE.md.
// No AF3 weights or network code are included here.
#pragma once
#include <cmath>

#ifdef __CUDACC__
#define AF3RED_HD __host__ __device__
#else
#define AF3RED_HD
#endif

namespace af3red {

struct Alignment {
  double rotation[9], currentCenter[3], referenceCenter[3], msd;
  int count;
};

// One-sided Jacobi SVD of a 3x3 covariance. Like the supplied ReD reference,
// this is an orthogonal Procrustes fit WITHOUT determinant correction.
// The existing native rigidAlign enforces a proper rotation and is therefore
// intentionally not used here. Rank-deficient null spaces are completed safely.
AF3RED_HD inline void covarianceRotation(const double* h, double* rotation) {
  double a[9], v[9] = {1,0,0, 0,1,0, 0,0,1};
  for (int i = 0; i < 9; ++i) a[i] = h[i];
  for (int sweep = 0; sweep < 40; ++sweep) {
    bool changed = false;
    for (int p = 0; p < 2; ++p) for (int q = p + 1; q < 3; ++q) {
      double alpha = 0, beta = 0, gamma = 0;
      for (int k = 0; k < 3; ++k) {
        alpha += a[k*3+p]*a[k*3+p];
        beta += a[k*3+q]*a[k*3+q];
        gamma += a[k*3+p]*a[k*3+q];
      }
      if (fabs(gamma) <= 1e-15 * sqrt(alpha * beta) || fabs(gamma) < 1e-290) continue;
      const double zeta = (beta-alpha)/(2*gamma);
      const double t = (zeta >= 0 ? 1. : -1.)/(fabs(zeta)+hypot(1., zeta));
      const double c = 1/sqrt(1+t*t), s = c*t;
      for (int k = 0; k < 3; ++k) {
        double ap = a[k*3+p], aq = a[k*3+q];
        a[k*3+p] = c*ap-s*aq; a[k*3+q] = s*ap+c*aq;
        double vp = v[k*3+p], vq = v[k*3+q];
        v[k*3+p] = c*vp-s*vq; v[k*3+q] = s*vp+c*vq;
      }
      changed = true;
    }
    if (!changed) break;
  }
  double lengths[3] = {0,0,0}, u[9] = {};
  bool good[3] = {false,false,false};
  double largest = 0;
  for (int c = 0; c < 3; ++c) {
    for (int r = 0; r < 3; ++r) lengths[c] += a[r*3+c]*a[r*3+c];
    lengths[c] = sqrt(lengths[c]);
    if (lengths[c] > largest) largest = lengths[c];
  }
  for (int c = 0; c < 3; ++c) if (lengths[c] > largest*1e-12 && lengths[c] > 1e-150) {
    for (int r = 0; r < 3; ++r) u[r*3+c] = a[r*3+c]/lengths[c];
    good[c] = true;
  }
  for (int c = 0; c < 3; ++c) if (!good[c]) {
    double best[3] = {}, bestLength = -1;
    for (int axis = 0; axis < 3; ++axis) {
      double candidate[3] = {}; candidate[axis] = 1;
      for (int k = 0; k < 3; ++k) if (good[k]) {
        double dot = 0;
        for (int r = 0; r < 3; ++r) dot += candidate[r]*u[r*3+k];
        for (int r = 0; r < 3; ++r) candidate[r] -= dot*u[r*3+k];
      }
      double length = 0;
      for (int r = 0; r < 3; ++r) length += candidate[r]*candidate[r];
      if (length > bestLength) {
        bestLength = length;
        for (int r = 0; r < 3; ++r) best[r] = candidate[r];
      }
    }
    for (int r = 0; r < 3; ++r) u[r*3+c] = best[r]/sqrt(bestLength);
    good[c] = true;
  }
  // H = U S V^T, hence row-vector reference coordinates use V U^T.
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
    rotation[i*3+j] = 0;
    for (int k = 0; k < 3; ++k) rotation[i*3+j] += v[i*3+k]*u[j*3+k];
  }
}

AF3RED_HD inline double fittedDifference(const float* current, const float* reference,
                                         int token, int component, const Alignment& fit) {
  double fitted = fit.currentCenter[component];
  for (int k = 0; k < 3; ++k)
    fitted += (reference[token*3+k]-fit.referenceCenter[k])*fit.rotation[k*3+component];
  return current[token*3+component]-fitted;
}

// CA-only storage is sufficient: the reference aligns/measures only CAs, then
// broadcasts smoothed CA displacements to each residue's real atom slots.
AF3RED_HD inline Alignment fitCa(const float* current, const float* reference,
                                 const unsigned char* selected, int tokens) {
  Alignment fit{};
  for (int t = 0; t < tokens; ++t) if (selected[t]) {
    ++fit.count;
    for (int k = 0; k < 3; ++k) {
      fit.currentCenter[k] += current[t*3+k];
      fit.referenceCenter[k] += reference[t*3+k];
    }
  }
  if (!fit.count) {
    fit.rotation[0] = fit.rotation[4] = fit.rotation[8] = 1;
    return fit;
  }
  for (int k = 0; k < 3; ++k) {
    fit.currentCenter[k] /= fit.count; fit.referenceCenter[k] /= fit.count;
  }
  double h[9] = {};
  for (int t = 0; t < tokens; ++t) if (selected[t])
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
      h[i*3+j] += (current[t*3+i]-fit.currentCenter[i])*(reference[t*3+j]-fit.referenceCenter[j]);
  covarianceRotation(h, fit.rotation);
  for (int t = 0; t < tokens; ++t) if (selected[t])
    for (int k = 0; k < 3; ++k) {
      double d = fittedDifference(current, reference, t, k, fit); fit.msd += d*d;
    }
  fit.msd /= fit.count;
  return fit;
}

AF3RED_HD inline double gaussianFactor(double msd, double sigma, double noise) {
  const double width = sigma+noise;
  return exp(-msd/(2*width*width));
}

// CPU oracle for the kernel implementation. chain[t] is zero outside the
// selected fit/confidence mask; smoothing never crosses such gaps or chains.
inline void gradientCpu(const float* current, const float* history,
                         const unsigned char* accepted, int histories,
                         const unsigned char* selected, const int* chain, int tokens,
                         int smooth, double sigma, double weight, double noise,
                         double tmin, float* gradient) {
  for (int i = 0; i < tokens*3; ++i) gradient[i] = 0;
  if (!(weight > 0) || !(noise > tmin) || !histories) return;
  if (smooth > tokens-1) smooth = tokens-1;
  for (int h = 0; h < histories; ++h) if (accepted[h]) {
    const float* ref = history + (long long)h*tokens*3;
    Alignment fit = fitCa(current, ref, selected, tokens);
    if (!fit.count) continue;
    const double width = sigma+noise;
    const double scale = -weight*gaussianFactor(fit.msd,sigma,noise)/(fit.count*width*width);
    for (int t = 0; t < tokens; ++t) if (chain[t]) {
      double sums[3] = {}; int count = 0;
      const int lo = t > smooth ? t-smooth : 0, hi = t+smooth < tokens ? t+smooth : tokens-1;
      for (int r = lo; r <= hi; ++r) if (chain[r] == chain[t]) {
        ++count;
        for (int k = 0; k < 3; ++k) sums[k] += fittedDifference(current,ref,r,k,fit);
      }
      for (int k = 0; k < 3; ++k) gradient[t*3+k] += (float)(scale*sums[k]/count);
    }
  }
}

}  // namespace af3red
#undef AF3RED_HD
