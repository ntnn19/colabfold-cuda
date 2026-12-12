// Added by Biomni. SPDX-License-Identifier: Apache-2.0
// Native AF3 reference-style row permutation, without a framework dependency.
// Algorithm specification: supplied AlphaFold 3 featurization.py,
// shuffle_msa / gumbel_argsort_sample_idx / _padding_consistent_rng.
// Copyright 2024 DeepMind Technologies Limited; source licensed CC BY-NC-SA 4.0.
// This independently written implementation does not establish featurizer or
// prediction parity: native P is the input pool's actual (not bucket-padded) depth.
#ifndef AF3_RED_COMPAT_MSA_H_
#define AF3_RED_COMPAT_MSA_H_

#include "red_compat_rng.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace af3compat {

// Equal float32 scores use descending source index. JAX requests an UNSTABLE
// ascending sort then reverses it; its equal-key order is backend-dependent.
// Therefore exact parity is asserted only for fixtures with distinct scores.
inline std::vector<int> msaOrder(const std::vector<float>& scores, int count) {
  if (count < 0) throw std::invalid_argument("MSA count must be nonnegative");
  std::vector<int> order(scores.size());
  for (std::size_t r = 0; r < scores.size(); ++r) {
    if (!std::isfinite(scores[r])) throw std::invalid_argument("Nonfinite MSA score");
    order[r] = static_cast<int>(r);
  }
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return scores[a] != scores[b] ? scores[a] > scores[b] : a > b;
  });
  if (order.size() > static_cast<std::size_t>(count)) order.resize(count);
  return order;
}

// maskAt(r,c) reads either a float mask or the native packed mask bit, so the
// whole P*n pool need not be unpacked or copied to the accelerator.
template <class MaskAt>
inline std::vector<float> msaScores(uint32_t seed, int pass, int rows,
                                    int columns, MaskAt maskAt) {
  if (rows < 0 || columns < 0)
    throw std::invalid_argument("MSA dimensions must be nonnegative");
  const Key key = msaKey(seed, pass);
  std::vector<float> scores(static_cast<std::size_t>(rows));
  for (int r = 0; r < rows; ++r) {
    float sum = 0;
    for (int c = 0; c < columns; ++c) {
      const float mask = maskAt(r, c);
      if (!std::isfinite(mask)) throw std::invalid_argument("Nonfinite MSA mask");
      sum = detail::add(sum, mask);
    }
    const float clipped = std::min(1.0f, std::max(0.0f, sum));
    const float logit = detail::mul(detail::sub(clipped, 1.0f), 1000000.0f);
    // _grid_keys folds in EACH coordinate; the one-dimensional row is folded
    // into a new scalar key rather than used as a random-array counter.
    scores[r] = detail::add(logit, gumbel(foldIn(key, static_cast<uint32_t>(r)), 0));
  }
  return scores;
}

template <class MaskAt>
inline std::vector<int> msaSelectRows(uint32_t seed, int pass, int rows,
                                      int count, int columns, MaskAt maskAt) {
  return msaOrder(msaScores(seed, pass, rows, columns, maskAt), count);
}

}  // namespace af3compat
#endif  // AF3_RED_COMPAT_MSA_H_
