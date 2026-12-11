#include "RefineDSP.h"
#include "FlowWeights.h"
#include "IdentityWeights.h"
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace {
constexpr int H = 512, N = 2*H, K = H+1, Bands = 12, Context = 24;
constexpr int RingSize = 2*Context+4, Width = 48, Conditions = 19;
constexpr int Edges[Bands+1]{0,3,6,10,16,25,40,64,100,157,245,360,513};
using Stereo = std::array<float, H*2>;
using Bin = std::complex<float>;
using Spectrum = std::array<Bin, K>;
using Features = std::array<std::array<float, 6>, Bands>;
using Gains = std::array<std::array<float, 2>, Bands>;

struct Transform {
    vDSP_DFT_Setup forward = nullptr, inverse = nullptr;
    std::array<float, N> real{}, imag{}, transformedReal{}, transformedImag{}, window{};
    Transform() {
        forward = vDSP_DFT_zop_CreateSetup(nullptr, N, vDSP_DFT_FORWARD);
        inverse = vDSP_DFT_zop_CreateSetup(nullptr, N, vDSP_DFT_INVERSE);
        if (!forward || !inverse) {
            if (forward) vDSP_DFT_DestroySetup(forward);
            if (inverse) vDSP_DFT_DestroySetup(inverse);
            throw std::runtime_error("FFT setup failed");
        }
        for (int i = 0; i < N; ++i) window[i] = std::sin(M_PI*i/N);
    }
    ~Transform() { vDSP_DFT_DestroySetup(forward); vDSP_DFT_DestroySetup(inverse); }
    void analyze(const float *previous, const float *now, int ch, Spectrum &out) {
        for (int i=0; i<H; ++i) {
            real[i] = previous[2*i+ch]*window[i];
            real[i+H] = now[2*i+ch]*window[i+H];
        }
        imag.fill(0);
        vDSP_DFT_Execute(forward, real.data(), imag.data(), transformedReal.data(), transformedImag.data());
        for (int i=0; i<K; ++i) out[i] = {transformedReal[i], transformedImag[i]};
    }
    void synthesize(const Spectrum &bins) {
        for (int i=0; i<K; ++i) { real[i]=bins[i].real(); imag[i]=bins[i].imag(); }
        imag[0]=imag[H]=0;
        for (int i=1; i<H; ++i) { real[N-i] = real[i]; imag[N-i] = -imag[i]; }
        vDSP_DFT_Execute(inverse, real.data(), imag.data(), transformedReal.data(), transformedImag.data());
        for (int i=0; i<N; ++i) real[i]=transformedReal[i]*window[i]/N;
    }
};

struct Frame {
    Stereo dry{}, voice{};
    std::array<Spectrum,2> bv{}, vv{};
    Features features{};
    bool hasEstimatedVoice=false;
};

void measure(Frame &frame) {
    constexpr float eps=1e-8f;
    float energy[Bands]{};
    float mean=0;
    for (int band=0; band<Bands; ++band) {
        double eb=0, ev=0, cross=0, sb=0, sv=0;
        for (int k=Edges[band]; k<Edges[band+1]; ++k) {
            for (int ch=0; ch<2; ++ch) {
                const auto &b=frame.bv[ch][k], &v=frame.vv[ch][k];
                eb+=std::norm(b); ev+=std::norm(v); cross+=std::real(b*std::conj(v));
            }
            sb+=std::norm((frame.bv[1][k]-frame.bv[0][k])*0.5f);
            sv+=std::norm((frame.vv[1][k]-frame.vv[0][k])*0.5f);
        }
        double count=Edges[band+1]-Edges[band];
        eb/=2*count; ev/=2*count; cross/=2*count; sb/=count; sv/=count;
        auto &f=frame.features[band];
        f[0]=std::clamp(std::log((eb+eps)/(ev+eps)),-8.,8.);
        f[1]=cross/std::sqrt((eb+eps)*(ev+eps));
        f[2]=sb/(eb+eps); f[3]=sv/(ev+eps);
        energy[band]=eb+ev; mean+=energy[band]/Bands;
        f[5]=std::clamp(std::log10(energy[band]+eps),-7.f,4.f);
    }
    for (int band=0; band<Bands; ++band)
        frame.features[band][4]=std::clamp(std::log((energy[band]+eps)/(mean+eps)),-8.f,8.f);
}

uint32_t hash32(uint32_t x) {
    x=(x^(x>>16))*0x7feb352dU;
    x=(x^(x>>15))*0x846ca68bU;
    return x^(x>>16);
}
using NoiseState = std::array<std::array<double,2>,Bands>;
Gains initialNoise(long t, NoiseState &prior) {
    Gains seed{};
    constexpr double rho=.85;
    const double scale=t==0 ? 1. : std::sqrt(1.-rho*rho);
    for (int b=0;b<Bands;++b) {
        uint32_t counter=uint32_t(t)*Bands+uint32_t(b)+20261211U;
        double u=(double(hash32(2*counter))+.5)/4294967296.;
        double theta=2*M_PI*(double(hash32(2*counter+1))+.5)/4294967296.;
        double radius=.25*scale*std::sqrt(-2*std::log(u));
        prior[b][0]=rho*prior[b][0]+radius*std::cos(theta);
        prior[b][1]=rho*prior[b][1]+radius*std::sin(theta);
        seed[b][0]=prior[b][0]; seed[b][1]=prior[b][1];
    }
    return seed;
}

struct Network {
    const float *w1, *b1, *w2, *b2, *w3, *b3;
};
void affine(const float *x,int from,int to,const float *weights,const float *bias,float *out,bool tanh) {
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,Bands,to,from,1,x,from,weights,to,0,out,to);
    for (int i=0;i<Bands*to;++i) {
        float v=out[i]+bias[i%to]; out[i]=tanh?std::tanh(v):v;
    }
}
void predict(const Network &model, const float *features, Gains &g, float time, bool flow) {
    constexpr int inputs=Conditions+3;
    float x[Bands*inputs], hidden[Bands*Width], hidden2[Bands*Width], y[Bands*2];
    for (int b=0;b<Bands;++b) {
        std::copy_n(features+b*Conditions, Conditions, x+b*inputs);
        x[b*inputs+Conditions]=g[b][0]; x[b*inputs+Conditions+1]=g[b][1]; x[b*inputs+Conditions+2]=time;
    }
    affine(x,inputs,Width,model.w1,model.b1,hidden,true);
    affine(hidden,Width,Width,model.w2,model.b2,hidden2,true);
    affine(hidden2,Width,2,model.w3,model.b3,y,false);
    for (int b=0;b<Bands;++b)
        for (int j=0;j<2;++j) g[b][j] = flow ? g[b][j]+y[2*b+j]*.25f : y[2*b+j];
}
}

struct RefineDSP {
    int mode;
    Transform fft;
    std::array<Frame,RingSize> ring{};
    Stereo prevMix{}, prevVoice{}, prevBacking{}, wetTail{};
    Gains smoothed{};
    NoiseState noise{};
    float previousOpening=0;
    long analyzed=-1, target=0;
    bool finished=false;
    explicit RefineDSP(int m): mode(m) {}
    void reset() {
        prevMix.fill(0); prevVoice.fill(0); prevBacking.fill(0); wetTail.fill(0);
        smoothed={}; noise={}; previousOpening=0; analyzed=-1; target=0; finished=false;
    }
    const Frame &frame(long i) { return ring[std::clamp(i,0L,analyzed)%RingSize]; }
    void analyze(const float *mix, const float *voice) {
        Frame &f=ring[++analyzed%RingSize];
        f.dry=prevMix; f.voice=prevVoice;
        if (mode) {
            Stereo backing;
            for (int i=0;i<2*H;++i) backing[i]=mix[i]-voice[i];
            for (int ch=0;ch<2;++ch) {
                fft.analyze(prevBacking.data(),backing.data(),ch,f.bv[ch]);
                fft.analyze(prevVoice.data(),voice,ch,f.vv[ch]);
            }
            if (mode==4) {
                f.hasEstimatedVoice=std::any_of(f.vv.begin(),f.vv.end(),[](const Spectrum &channel) {
                    return std::any_of(channel.begin(),channel.end(),[](Bin v){ return v!=Bin{}; });
                });
            }
            measure(f); prevBacking=backing;
        }
        std::copy_n(mix,2*H,prevMix.begin()); std::copy_n(voice,2*H,prevVoice.begin());
    }
    Gains gains(long t,float &opening) {
        float condition[Bands*Conditions];
        double score=identityBias;
        for (int b=0;b<Bands;++b) {
            float *c=&condition[b*Conditions];
            for (int f=0;f<6;++f) {
                float prev=0,next=0;
                for (int i=1;i<=Context;++i) {
                    prev+=frame(t-i).features[b][f]; next+=frame(t+i).features[b][f];
                }
                c[f]=frame(t).features[b][f]; c[f+6]=prev/Context; c[f+12]=next/Context;
            }
            if (mode==4) {
                // The gate uses raw, context-averaged stereo features.
                for (int j=0;j<5;++j) {
                    float x=(2*c[j]+c[j+6]+c[j+12])*.25f;
                    score+=identityLinear[b*5+j]*x;
                }
            }
            c[18]=2.f*b/(Bands-1)-1;
            for (int j=0;j<Conditions;++j) c[j]=(c[j]-gen_mu[j])/gen_sd[j];
        }
        if (mode==4) {
            const double probability=1./(1.+std::exp(-std::clamp(score,-80.,80.)));
            const float x=std::clamp((float(probability)-identityLow)/(identityHigh-identityLow),0.f,1.f);
            opening=frame(t).hasEstimatedVoice ? x*x*(3.f-2.f*x) : 0.f;
        }
        Gains g=mode==2 ? initialNoise(t,noise) : Gains{};
        const Network model = mode==1 ? Network{reg_w1,reg_b1,reg_w2,reg_b2,reg_w3,reg_b3}
                                      : Network{flow_w1,flow_b1,flow_w2,flow_b2,flow_w3,flow_b3};
        const int steps=mode==1?1:4;
        for (int i=0;i<steps;++i) predict(model,condition,g,float(i)/steps,mode!=1);
        for (int b=0;b<Bands;++b) for (int j=0;j<2;++j)
            smoothed[b][j] = .7f*smoothed[b][j]+.3f*.25f*std::clamp(g[b][j],-1.f,1.f);
        return smoothed;
    }
    void render(long t,float *output,float *dry) {
        const auto &f=frame(t);
        if (dry) std::copy(f.dry.begin(),f.dry.end(),dry);
        if (!mode) { std::copy(f.voice.begin(),f.voice.end(),output); return; }
        float opening=1.f;
        auto gain=gains(t,opening);
        const float last=t==0 ? opening : previousOpening;
        for (int ch=0;ch<2;++ch) {
            Spectrum correction;
            for (int b=0;b<Bands;++b) for (int k=Edges[b];k<Edges[b+1];++k)
                correction[k]=gain[b][0]*f.bv[ch][k]+gain[b][1]*f.vv[ch][k];
            fft.synthesize(correction);
            for (int i=0;i<H;++i) {
                const int j=2*i+ch;
                output[j]=f.voice[j]-(wetTail[j]+fft.real[i]);
                if (mode==4) {
                    const float gate=last+(opening-last)*(float(i+1)/H);
                    output[j]=gate==0.f ? 0.f : gate*output[j];
                }
                wetTail[j]=fft.real[i+H];
            }
        }
        previousOpening=opening;
    }
};
RefineDSP *refine_create(int mode) {
    if(mode<0||mode>4) return nullptr;
    try { return new RefineDSP(mode); } catch (...) { return nullptr; }
}
void refine_destroy(RefineDSP *s){ delete s; }
void refine_reset(RefineDSP *s){ if(s) s->reset(); }
int refine_delay_frames(){ return (Context+1)*H; }
int refine_process_512(RefineDSP *s,const float *mix,const float *voice,float *out,float *dry) {
    if(!s||!mix||!voice||!out||s->finished) return -1;
    s->analyze(mix,voice);
    if (s->analyzed >= Context) {
        long t=s->target++; s->render(t,out,dry); if(t>0) return 1;
    }
    std::fill_n(out,2*H,0.f);
    if(dry) std::fill_n(dry,2*H,0.f);
    return 0;
}
int refine_finish_512(RefineDSP *s,float *out,float *dry) {
    if(!s||!out) return -1;
    if(!s->finished) {
        s->finished=true;
        if(s->analyzed<0) return 0;
        Stereo zeros{}; s->analyze(zeros.data(),zeros.data());
    }
    while(s->target<=s->analyzed) {
        long t=s->target++; s->render(t,out,dry); if(t>0) return 1;
    }
    return 0;
}
