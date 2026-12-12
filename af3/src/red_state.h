// Added by Biomni
// AF3-ReD seed/history and masking port. CC BY-NC-SA 4.0.
// See RED_NOTICE.md and RED_LICENSE. Does not contain model parameters.
#pragma once
#include "red_math.h"
#include "red_options.h"
#include <algorithm>
#include <set>
#include <stdexcept>
#include <vector>

namespace af3red {

inline std::string chainName(int asym) {
  std::string result;
  for (int a = asym-1; a >= 0; a = a/26-1) result.insert(result.begin(),char('A'+a%26));
  return result;
}

struct Layout {
  int tokens = 0, dense = 0;
  std::vector<int> caSlot, chain;
  std::vector<unsigned char> selected;
  std::vector<float> live;
};

inline Layout makeLayout(int tokens, int dense, const float* live,
                         const int* names, const int* asym, const int* residue,
                         const int* isRna, const int* isDna, const float* seqMask,
                         const Options& options) {
  if (tokens < 1 || dense < 1) throw std::runtime_error("AF3-ReD: empty atom layout");
  Layout l; l.tokens=tokens; l.dense=dense;
  l.caSlot.assign(tokens,-1); l.chain.assign(tokens,0); l.selected.assign(tokens,0);
  l.live.assign(live,live+(size_t)tokens*dense);
  std::set<std::string> requested(options.fitChains.begin(),options.fitChains.end()), found;
  for (int t=0;t<tokens;++t) {
    if (!(seqMask[t]>0) || residue[t]<0 || isRna[t] || isDna[t] || asym[t]<=0) continue;
    for (int a=0;a<dense;++a) {
      int i=t*dense+a;
      if (live[i]>0 && names[i*4]==35 && names[i*4+1]==33 && !names[i*4+2] && !names[i*4+3]) {
        if (l.caSlot[t]>=0) throw std::runtime_error("AF3-ReD: multiple CA atoms in a token");
        l.caSlot[t]=i;
      }
    }
    const std::string name=chainName(asym[t]);
    if (l.caSlot[t]>=0 && (options.fitAll || requested.count(name))) {
      l.selected[t]=1; l.chain[t]=asym[t]; found.insert(name);
    }
  }
  if (!options.fitAll) for (const auto& name:requested)
    if (!found.count(name)) throw std::runtime_error("AF3-ReD: no protein CA atoms in requested chain "+name);
  if (std::count(l.selected.begin(),l.selected.end(),1)<3)
    throw std::runtime_error("AF3-ReD requires at least three selected protein CA atoms");
  return l;
}

struct History {
  Options options;
  Layout layout;
  std::vector<float> coordinates;          // [history][token][3], CA only
  std::vector<unsigned char> accepted;
  int rounds = 0, firstSamples = 0;
  History(const Options& o, Layout l):options(o),layout(std::move(l)) {}

  std::vector<float> gather(const float* full) const {
    std::vector<float> ca((size_t)layout.tokens*3,0);
    for (int t=0;t<layout.tokens;++t) if (layout.caSlot[t]>=0)
      for (int k=0;k<3;++k) {
        float x=full[(size_t)layout.caSlot[t]*3+k];
        if (!std::isfinite(x)) throw std::runtime_error("AF3-ReD: non-finite CA coordinate");
        ca[t*3+k]=x;
      }
    return ca;
  }

  bool admit(const float* ca) const {
    if (!options.restrict) return true;
    // The reference compares to the FIRST seed's samples only. An inactive
    // history's masked RMSD is zero. Preserve that behavior, including cut=0.
    if (!rounds) return 0. < options.cutRmsd;
    for (int h=0;h<firstSamples;++h) {
      const double rmsd=accepted[h] ? sqrt(fitCa(ca,coordinates.data()+(size_t)h*layout.tokens*3,
                                                 layout.selected.data(),layout.tokens).msd) : 0.;
      if (rmsd < options.cutRmsd) return true;
    }
    return false;
  }

  // Call ONCE after all of one seed's samples and confidence heads complete.
  // This is deliberately outside the within-seed sample loop.
  void finishSeed(const std::vector<float>& full, const std::vector<std::vector<float>>& plddt) {
    const size_t stride=(size_t)layout.tokens*layout.dense*3, n=plddt.size();
    if (!n || full.size()!=n*stride) throw std::runtime_error("AF3-ReD: incomplete seed sample batch");
    std::vector<float> next; next.reserve(n*(size_t)layout.tokens*3);
    std::vector<unsigned char> nextAccepted;
    for (size_t s=0;s<n;++s) {
      if (plddt[s].size()!=(size_t)layout.tokens*layout.dense)
        throw std::runtime_error("AF3-ReD: confidence atom layout mismatch");
      auto ca=gather(full.data()+s*stride);
      nextAccepted.push_back(admit(ca.data()));
      next.insert(next.end(),ca.begin(),ca.end());
    }
    if (!rounds) {
      // Fixed mask from the mean CA pLDDT across the FIRST seed's samples.
      // Added by Biomni: bias.create_plddt_mask reduces float32 confidence
      // outputs in float32, then compares to a float32 scalar cutoff. Using
      // double here can admit a CA whose reference mean rounds to the cutoff,
      // changing the frozen fit/force mask for all subsequent seeds.
      auto selected=layout.selected;
      for (int t=0;t<layout.tokens;++t) if (selected[t]) {
        float mean=0;
        for (size_t s=0;s<n;++s) {
          const float value=plddt[s][layout.caSlot[t]];
          if (!std::isfinite(value)) throw std::runtime_error("AF3-ReD: non-finite CA pLDDT");
          mean+=value;
        }
        mean/=static_cast<float>(n);
        if (!(mean>static_cast<float>(options.plddtMin))) selected[t]=0;
      }
      if (std::count(selected.begin(),selected.end(),1)<3)
        throw std::runtime_error("AF3-ReD: fewer than three selected CAs pass first-seed mean pLDDT; lower --plddt-min");
      layout.selected=std::move(selected);
      for (int t=0;t<layout.tokens;++t) if (!layout.selected[t]) layout.chain[t]=0;
      firstSamples=(int)n;
    }
    coordinates.insert(coordinates.end(),next.begin(),next.end());
    accepted.insert(accepted.end(),nextAccepted.begin(),nextAccepted.end());
    ++rounds;
  }
};

}  // namespace af3red
