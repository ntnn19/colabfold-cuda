// Added by Biomni
// Native AF3-ReD force kernels. Adapted from AF3-ReD bias.py; CC BY-NC-SA 4.0.
// See RED_NOTICE.md and RED_LICENSE. No weights, cuBLAS, or model dependency.
#pragma once
#include "red_state.h"
#include <cuda_runtime.h>
#include <string>

namespace af3red {

inline void cudaCheck(cudaError_t error) {
  if (error!=cudaSuccess) throw std::runtime_error(std::string("AF3-ReD CUDA: ")+cudaGetErrorString(error));
}

template<class T> struct DeviceArray {
  T* data=nullptr;
  DeviceArray()=default;
  DeviceArray(const DeviceArray&)=delete;
  DeviceArray& operator=(const DeviceArray&)=delete;
  ~DeviceArray() { if (data) cudaFree(data); }
  void allocate(size_t n) { if (n) cudaCheck(cudaMalloc(reinterpret_cast<void**>(&data),n*sizeof(T))); }
  void upload(const T* host,size_t n,cudaStream_t stream) {
    allocate(n);
    if (n) cudaCheck(cudaMemcpyAsync(data,host,n*sizeof(T),cudaMemcpyHostToDevice,stream));
  }
};

static __global__ void redGatherCa(const float* noisy,float* ca,const int* slots,int tokens,size_t atoms,size_t total) {
  const size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=total) return;
  const size_t s=i/(tokens*3), t=(i/3)%tokens, k=i%3;
  ca[i]=slots[t]>=0 ? noisy[(s*atoms+(size_t)slots[t])*3+k] : 0;
}

// One independent fit per (sample,reference), with double-precision small SVD.
// The covariance reduction is serial for reproducibility; the large displacement,
// smoothing, history sum and atom-update operations below are parallel kernels.
static __global__ void redFit(const float* ca,const float* history,const unsigned char* selected,
                              int tokens,int histories,Alignment* fits) {
  const int pair=(int)blockIdx.x;
  if (!threadIdx.x)
    fits[pair]=fitCa(ca+(size_t)(pair/histories)*tokens*3,
                    history+(size_t)(pair%histories)*tokens*3,selected,tokens);
}

static __global__ void redDifferences(const float* ca,const float* history,const unsigned char* selected,
                                      int tokens,int histories,const Alignment* fits,float* differences,size_t total) {
  const size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=total) return;
  const size_t pair=i/((size_t)tokens*3), t=(i/3)%tokens, k=i%3;
  differences[i]=selected[t] ? (float)fittedDifference(ca+(pair/histories)*tokens*3,
                              history+(pair%histories)*tokens*3,(int)t,(int)k,fits[pair]) : 0;
}

static __global__ void redSmoothAndSum(const float* differences,const Alignment* fits,const int* chain,
                                       int tokens,int histories,int smooth,double sigma,double noise,
                                       double weight,float* gradient,size_t total) {
  const size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=total) return;
  const size_t sample=i/((size_t)tokens*3); const int t=(int)((i/3)%tokens), k=(int)(i%3);
  double sum=0;
  if (chain[t]) {
    const int lo=t>smooth ? t-smooth : 0, hi=t+smooth<tokens ? t+smooth : tokens-1;
    for (int h=0;h<histories;++h) {
      const size_t pair=sample*histories+h;
      double local=0; int count=0;
      for (int r=lo;r<=hi;++r) if (chain[r]==chain[t]) {
        local+=differences[(pair*tokens+r)*3+k]; ++count;
      }
      const double width=sigma+noise;
      sum+=-weight*gaussianFactor(fits[pair].msd,sigma,noise)*local/(count*fits[pair].count*width*width);
    }
  }
  gradient[i]=(float)sum;
}

static __global__ void redAddUpdate(float* answer,const float* gradient,const float* live,int dense,
                                    int tokens,size_t atoms,float timestep,size_t total) {
  const size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=total) return;
  const size_t slot=(i/3)%atoms, sample=i/(atoms*3);
  if (live[slot]>0) answer[i]+=timestep*gradient[(sample*tokens+slot/dense)*3+i%3];
}

// Own allocations, never sampler scratch: releaseScratch() and captured denoiser
// graphs cannot invalidate them. No device allocation exists when history is
// empty. The instance lasts for one complete seed's diffusion batch.
class DeviceBias {
  int tokens_,dense_,histories_=0,samples_,smooth_,appliedSteps_=0;
  size_t atoms_;
  double sigma_,weight_,tmin_;
  cudaStream_t stream_;
  DeviceArray<int> slots_,chain_;
  DeviceArray<unsigned char> selected_;
  DeviceArray<float> live_,history_,ca_,differences_,gradient_;
  DeviceArray<Alignment> fits_;
public:
  DeviceBias(const History& state,int samples,cudaStream_t stream):
    tokens_(state.layout.tokens),dense_(state.layout.dense),samples_(samples),
    smooth_(std::min(state.options.smooth,state.layout.tokens-1)),
    atoms_((size_t)tokens_*dense_),sigma_(state.options.sigma),
    weight_(state.options.weight),tmin_(state.options.tmin),stream_(stream) {
    if (!state.options.active() || samples_<1) return;
    std::vector<float> active;
    for (size_t h=0;h<state.accepted.size();++h) if (state.accepted[h]) {
      const auto begin=state.coordinates.begin()+h*(size_t)tokens_*3;
      active.insert(active.end(),begin,begin+(size_t)tokens_*3); ++histories_;
    }
    if (!histories_) return;
    slots_.upload(state.layout.caSlot.data(),tokens_,stream_);
    chain_.upload(state.layout.chain.data(),tokens_,stream_);
    selected_.upload(state.layout.selected.data(),tokens_,stream_);
    live_.upload(state.layout.live.data(),atoms_,stream_);
    history_.upload(active.data(),active.size(),stream_);
    ca_.allocate((size_t)samples_*tokens_*3);
    fits_.allocate((size_t)samples_*histories_);
    differences_.allocate((size_t)samples_*histories_*tokens_*3);
    gradient_.allocate((size_t)samples_*tokens_*3);
    // The temporary pageable host 'active' buffer must outlive its transfer.
    cudaCheck(cudaStreamSynchronize(stream_));
  }

  int histories() const { return histories_; }
  int appliedSteps() const { return appliedSteps_; }
  void apply(const float* noisy,float* answer,double nextNoise,double timestep) {
    if (!histories_ || !(nextNoise>tmin_)) return;
    const size_t caCount=(size_t)samples_*tokens_*3, diffCount=caCount*histories_, all3=(size_t)samples_*atoms_*3;
    redGatherCa<<<(unsigned)((caCount+255)/256),256,0,stream_>>>(noisy,ca_.data,slots_.data,tokens_,atoms_,caCount);
    redFit<<<samples_*histories_,1,0,stream_>>>(ca_.data,history_.data,selected_.data,tokens_,histories_,fits_.data);
    redDifferences<<<(unsigned)((diffCount+255)/256),256,0,stream_>>>(ca_.data,history_.data,selected_.data,
                          tokens_,histories_,fits_.data,differences_.data,diffCount);
    redSmoothAndSum<<<(unsigned)((caCount+255)/256),256,0,stream_>>>(differences_.data,fits_.data,chain_.data,
                          tokens_,histories_,smooth_,sigma_,nextNoise,weight_,gradient_.data,caCount);
    // ReD adds its gradient to the diffusion derivative, NOT directly to the
    // denoised prediction. 'timestep' is stepScale*(nextNoise-tHat), negative.
    redAddUpdate<<<(unsigned)((all3+255)/256),256,0,stream_>>>(answer,gradient_.data,live_.data,dense_,tokens_,atoms_,
                                                          (float)timestep,all3);
    cudaCheck(cudaGetLastError());
    ++appliedSteps_;
  }
};

}  // namespace af3red
