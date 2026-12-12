// Added by Biomni
// Independent validation of AF3-ReD bias.py by Jun Ohnuki and Kei-ichi Okazaki.
// Mathematical adaptation: CC BY-NC-SA 4.0; see RED_NOTICE.md and RED_LICENSE.
// CUDA actual results use production DeviceBias; expected results use only the
// standalone polar-decomposition oracle. NOT vanilla-framework parity.
#include "red_independent_reference.h"
#include "../src/red_cuda.cuh"
#include <cstring>

namespace ri = red_independent;

namespace {
void checkCuda(cudaError_t e, const char* expression, int line) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(expression)+" line "+std::to_string(line)+": "+
                                 cudaGetErrorString(e));
}
#define CUDA_OK(e) checkCuda((e),#e,__LINE__)
void cleanup(cudaError_t e) noexcept {
    if (e != cudaSuccess) { std::cerr << cudaGetErrorString(e) << '\n'; std::abort(); }
}
struct Stream {
    cudaStream_t value=nullptr;
    Stream() { CUDA_OK(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking)); }
    ~Stream() { cleanup(cudaStreamDestroy(value)); }
    Stream(const Stream&)=delete;
    Stream& operator=(const Stream&)=delete;
};
struct Buffer {
    float* data=nullptr;
    explicit Buffer(std::size_t n) { CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&data),n*sizeof(float))); }
    ~Buffer() { cleanup(cudaFree(data)); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
};
af3red::History nativeState(const ri::Fixture& f, bool reflected, const ri::State& expected) {
    af3red::Layout l;
    l.tokens=f.initial.tokens; l.dense=f.initial.dense; l.caSlot=f.initial.slots;
    l.chain=f.initial.chain; l.selected=f.initial.selected; l.live=f.initial.live;
    af3red::Options o;
    o.enabled=f.p.enabled; o.weight=f.p.weight; o.sigma=f.p.sigma; o.tmin=f.p.tmin;
    o.smooth=f.p.smooth; o.restrict=f.p.restrict; o.cutRmsd=f.p.cutoff; o.plddtMin=f.p.confidence;
    af3red::History h(o,l);
    for (const auto& seed : f.seeds(reflected)) h.finishSeed(seed.xyz,seed.confidence);
    ri::require(h.accepted==expected.accepted && h.layout.selected==expected.layout.selected &&
                h.layout.chain==expected.layout.chain && h.firstSamples==expected.firstSamples,
                "CPU seed lifecycle agrees with independent masks/admission before upload");
    return h;
}

std::size_t executions=0;
void run(const ri::Fixture& f, const ri::State& s, const af3red::History& h,
         int samples, double noise, bool nonzero, const std::string& name,
         cudaStream_t stream) {
    const std::size_t stride=f.initial.stride(), total=stride*samples, atoms=stride/3;
    Buffer noisyDevice(total), answerDevice(total);
    const auto baseline=f.baseline(samples);
    std::vector<float> actual(total), unchanged(total);
    af3red::DeviceBias device(h,samples,stream);
    const int expectedHistories=s.p.enabled && s.p.weight>0 ?
        static_cast<int>(std::count(s.accepted.begin(),s.accepted.end(),1)) : 0;
    ri::require(device.histories()==expectedHistories,name+": accepted history upload count");
    int applied=0;
    double worst=0;
    std::vector<double> negativeStep;
    // Same instance, same data with reversed dt, then changed sample inputs,
    // then the original input again. This catches stale CA/fit/gradient buffers.
    for (int repetition=0; repetition<4; ++repetition) {
        const auto noisy=f.noisy(samples,repetition==2 ? 1 : 0);
        const double timestep=repetition==1 ? 1.75 : (repetition==2 ? -.625 : -1.75);
        std::vector<double> displacement(total,0);
        for (int sample=0; sample<samples; ++sample) {
            const auto ca=ri::gather(s.layout,noisy.data()+sample*stride);
            const auto g=ri::gradient(s,ca,noise);
            double norm=0;
            for (const auto& v : g) for (double x : v) norm+=x*x;
            ri::require(nonzero ? norm>1e-5 : norm==0,name+": nonvacuous per-sample gradient");
            for (std::size_t atom=0; atom<atoms; ++atom) if (s.layout.live[atom]>0)
                for (int k=0; k<3; ++k)
                    displacement[sample*stride+atom*3+k]=timestep*g[atom/s.layout.dense][k];
        }
        CUDA_OK(cudaMemcpyAsync(noisyDevice.data,noisy.data(),total*sizeof(float),cudaMemcpyHostToDevice,stream));
        CUDA_OK(cudaMemcpyAsync(answerDevice.data,baseline.data(),total*sizeof(float),cudaMemcpyHostToDevice,stream));
        device.apply(noisyDevice.data,answerDevice.data,noise,timestep);
        CUDA_OK(cudaGetLastError());
        if (expectedHistories && noise>s.p.tmin) ++applied;
        CUDA_OK(cudaMemcpyAsync(actual.data(),answerDevice.data,total*sizeof(float),cudaMemcpyDeviceToHost,stream));
        CUDA_OK(cudaMemcpyAsync(unchanged.data(),noisyDevice.data,total*sizeof(float),cudaMemcpyDeviceToHost,stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        ri::require(device.appliedSteps()==applied,name+": repeated apply count");
        ri::require(!std::memcmp(noisy.data(),unchanged.data(),total*sizeof(float)),name+": noisy input unchanged");
        int nonCaChanged=0, positive=0, negative=0;
        if (repetition==0) negativeStep.resize(total);
        for (std::size_t i=0; i<total; ++i) {
            const std::size_t atom=(i/3)%atoms;
            const int token=static_cast<int>(atom/s.layout.dense);
            const double delta=static_cast<double>(actual[i])-baseline[i];
            const double expected=static_cast<double>(baseline[i])+displacement[i];
            // Explicit independent error budgets for BOTH absolute positions
            // and signed dense displacements; baseline size cannot hide errors.
            ri::near(actual[i],expected,1e-5,2e-6,name+": dense coordinate "+std::to_string(i));
            ri::near(delta,displacement[i],1e-5,3e-5,name+": signed displacement "+std::to_string(i));
            worst=std::max(worst,std::abs(delta-displacement[i]));
            if (!nonzero || !(s.layout.live[atom]>0) || !s.layout.chain[token])
                ri::require(!std::memcmp(&actual[i],&baseline[i],sizeof(float)),
                            name+": inactive/masked dense atom bit-exact");
            if (std::abs(displacement[i])>5e-4) {
                ri::require(delta*displacement[i]>0,name+": component sign");
                if (delta>0) ++positive; else ++negative;
                if (static_cast<int>(atom)!=s.layout.slots[token]) ++nonCaChanged;
            }
            if (repetition==0) negativeStep[i]=delta;
            if (repetition==1) ri::near(delta,-negativeStep[i],2e-6,2e-5,name+": timestep sign reversal");
            if (repetition==3) ri::near(delta,negativeStep[i],0,0,name+": repeat determinism");
        }
        if (nonzero)
            ri::require(positive>0 && negative>0 && nonCaChanged>0,
                        name+": signed nonzero live non-CA atom broadcast");
        ++executions;
    }
    std::cout << "PASS " << name << " (" << samples << " samples, four calls, max delta error "
              << worst << ")\n";
}

void suite(cudaStream_t stream) {
    for (int dense : {7,24,31}) {
        ri::Fixture f(dense,dense==31 ? 47 : 17);
        const std::string tag="dense="+std::to_string(dense);
        for (bool reflection : {false,true}) {
            const auto s=f.state(reflection);
            const auto h=nativeState(f,reflection,s);
            run(f,s,h,3,3.5,true,tag+(reflection ? "/O3-reflected-history" : "/multichain"),stream);
        }
        const auto original=f.state();
        const auto native=nativeState(f,false,original);
        for (int smooth : {0,1000000}) {
            auto s=original; auto h=native;
            s.p.smooth=h.options.smooth=smooth;
            run(f,s,h,2,3.5,true,tag+"/smoothing="+std::to_string(smooth),stream);
        }
        for (double noise : {1.5,2.0,2.0001}) {
            run(f,original,native,3,noise,noise>2,tag+"/strict-tmin="+std::to_string(noise),stream);
        }
        for (int mode=0; mode<4; ++mode) {
            auto s=original; auto h=native;
            if (mode==0) { s.history.clear(); s.accepted.clear(); h.coordinates.clear(); h.accepted.clear(); }
            if (mode==1) { std::fill(s.accepted.begin(),s.accepted.end(),0);
                          std::fill(h.accepted.begin(),h.accepted.end(),0); }
            if (mode==2) { s.p.enabled=false; h.options.enabled=false; }
            if (mode==3) { s.p.weight=0; h.options.weight=0; }
            run(f,s,h,3,3.5,false,tag+"/inactive-mode="+std::to_string(mode),stream);
        }
    }
}
}  // namespace

int main() {
    try {
        int count=0; CUDA_OK(cudaGetDeviceCount(&count));
        ri::require(count>0,"CUDA GPU required; absence is a failure, not a passing skip");
        CUDA_OK(cudaSetDevice(0));
        { Stream stream; suite(stream.value); CUDA_OK(cudaStreamSynchronize(stream.value)); }
        CUDA_OK(cudaDeviceSynchronize());
        std::cout << "PASS independent CUDA reference: " << executions << " executions, "
                  << ri::checks() << " checks; mathematical oracle, not framework parity\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL independent CUDA reference: " << e.what() << '\n';
        return 1;
    }
}
