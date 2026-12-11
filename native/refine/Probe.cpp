#include "RefineDSP.h"
extern "C" {
#include "VocalEngine.h"
}
#include <CoreFoundation/CoreFoundation.h>
#include <AudioToolbox/AudioToolbox.h>
#include <mach-o/dyld.h>
#include <sys/sysctl.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int H=512, Rate=44100, ModelDelay=128;
using Stereo = std::array<float,2*H>;
using Clock = std::chrono::steady_clock;
using Path = std::filesystem::path;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
void require(bool ok, const std::string &why) { if (!ok) throw std::runtime_error(why); }

struct Reader {
    ExtAudioFileRef file=nullptr;
    int64_t frames=0;
    explicit Reader(const Path &src) {
        const auto path=src.string();
        CFURLRef url=CFURLCreateFromFileSystemRepresentation(nullptr,(const UInt8*)path.data(),path.size(),false);
        require(url,"Invalid input path");
        auto status=ExtAudioFileOpenURL(url,&file);
        CFRelease(url);
        require(!status,"Cannot open input audio ("+std::to_string(status)+")");
        try {
            AudioStreamBasicDescription format{};
            UInt32 size=sizeof(format);
            require(!ExtAudioFileGetProperty(file,kExtAudioFileProperty_FileDataFormat,&size,&format),"Unreadable input format");
            require(format.mChannelsPerFrame==2 && format.mSampleRate==Rate &&
                    format.mFormatID==kAudioFormatLinearPCM,"Input must be stereo 44.1 kHz linear PCM (integer or float WAV)");
            size=sizeof(frames);
            require(!ExtAudioFileGetProperty(file,kExtAudioFileProperty_FileLengthFrames,&size,&frames) && frames>0,"Empty or unreadable audio");
            const AudioStreamBasicDescription client={double(Rate), kAudioFormatLinearPCM,
                kAudioFormatFlagsNativeFloatPacked, 8,1,8,2,32,0};
            require(!ExtAudioFileSetProperty(file,kExtAudioFileProperty_ClientDataFormat,sizeof(client),&client),"Unsupported PCM encoding");
        } catch(...) { ExtAudioFileDispose(file); throw; }
    }
    ~Reader() { if(file) ExtAudioFileDispose(file); }
    int read(Stereo &out) {
        AudioBufferList buffers={1,{{2,sizeof(out),out.data()}}};
        UInt32 n=H;
        require(!ExtAudioFileRead(file,&n,&buffers),"Audio read failed");
        std::fill(out.begin()+2*n,out.end(),0.f);
        return n;
    }
};

// WAV floats preserve levels above unity and avoid amplitude normalization.
struct Writer {
    FILE *file=nullptr;
    Path dest;
    int64_t frames, written=0;
    bool committed=false;
    Writer(const Path &path,int64_t n):dest(path), frames(n) {
        require(n<=(UINT32_MAX-48)/8,"Output exceeds RIFF's 4 GiB limit");
        const int fd=open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL,0644);
        require(fd>=0,"Cannot create output (choose a new path): "+path.string());
        file=fdopen(fd,"wb");
        if (!file) {close(fd); unlink(path.c_str()); throw std::runtime_error("Cannot open output stream"); }
        try {
            auto put=[&](const void *p,size_t count){ require(fwrite(p,1,count,file)==count,"WAV header write failed"); };
            auto u32=[&](uint32_t val){ put(&val,4); };
            auto u16=[&](uint16_t val){ put(&val,2); };
            put("RIFF",4); u32(48+n*8); put("WAVEfmt ",8); u32(16); u16(3); u16(2);
            u32(Rate); u32(Rate*8); u16(8); u16(32);
            put("fact",4); u32(4); u32(n); put("data",4); u32(n*8);
        } catch (...) { fclose(file); unlink(path.c_str()); throw; }
    }
    ~Writer() { if(file) fclose(file); if(!committed) unlink(dest.c_str()); }
    void append(const Stereo &out) {
        size_t n=std::min<int64_t>(H,frames-written);
        require(fwrite(out.data(),8,n,file)==n,"Audio write failed");
        written+=n;
    }
    void finish() {
        require(written==frames,"Internal alignment error: unexpected rendered length");
        int status=fclose(file); file=nullptr;
        require(!status,"Error finishing file");
        committed=true;
    }
};

struct Pipeline {
    std::unique_ptr<VocalStream,decltype(&vocal_destroy)> stem{nullptr,vocal_destroy};
    std::unique_ptr<RefineDSP,decltype(&refine_destroy)> post{nullptr,refine_destroy};
    std::array<float,ModelDelay*2> previous{};
    Stereo modelOut{}, alignedMix{}, alignedVoice{}, dryOut{}, voiceOut{}, mixdown{};
    int first=ModelDelay, used=0;
    int64_t accepted=0, outputFrames=0;
    double postTime=0, sum=0;
    float strength;
    Writer *writer;
    Pipeline(const Path &model,int mode,float s, Writer *dest):strength(s),writer(dest) {
        char error[512]{};
        stem.reset(vocal_create(model.c_str(),error,sizeof(error)));
        require(bool(stem),std::string("Separator initialization failed: ")+error);
        post.reset(refine_create(mode));
        require(bool(post),"Restoration initialization failed");
    }
    void consume(int result) {
        require(result>=0,"Restoration processing failed");
        if(!result) return;
        for (size_t i=0;i<mixdown.size();++i) mixdown[i]=dryOut[i]-strength*voiceOut[i];
        if(writer) writer->append(mixdown);
        for(float v:mixdown) sum+=double(v)*v;
        outputFrames+=H;
    }
    void process(const Stereo &in,int64_t limit) {
        char error[512]{};
        require(vocal_process(stem.get(),in.data(),modelOut.data(),1.f,error,sizeof(error)),error);
        auto tick=Clock::now();
        for (int i=first;i<H && accepted<limit;++i) {
            for (int c=0;c<2;++c) {
                float x=i<ModelDelay ? previous[i*2+c] : in[(i-ModelDelay)*2+c];
                alignedMix[2*used+c]=x;
                alignedVoice[2*used+c]=x-modelOut[2*i+c];
            }
            ++used; ++accepted;
            if(used==H) {
                consume(refine_process_512(post.get(),alignedMix.data(),alignedVoice.data(),voiceOut.data(),dryOut.data()));
                used=0;
            }
        }
        std::copy_n(in.end()-previous.size(),previous.size(),previous.begin()); first=0;
        postTime=elapsed(tick);
    }
    void finish(int64_t expected) {
        Stereo zero{};
        if(accepted<expected) process(zero,expected);
        require(accepted==expected,"Internal alignment error: missing input");
        if(used) {
            std::fill(alignedMix.begin()+2*used,alignedMix.end(),0.f);
            std::fill(alignedVoice.begin()+2*used,alignedVoice.end(),0.f);
            consume(refine_process_512(post.get(),alignedMix.data(),alignedVoice.data(),voiceOut.data(),dryOut.data()));
        }
        for(;;) {
            int result=refine_finish_512(post.get(),voiceOut.data(),dryOut.data());
            if(!result) break;
            consume(result);
        }
        require(outputFrames==((expected+H-1)/H)*H,"Internal alignment error: missing output");
    }
};

const std::array<const char *,5> names={"original","direct","flow","flow-zero","protected"};
int modeFrom(const std::string &name) {
    for(size_t i=0;i<names.size();++i) if(name==names[i]) return static_cast<int>(i);
    throw std::runtime_error("Unknown mode: "+name);
}
double quantile(std::vector<double> v,double p) {
    std::sort(v.begin(),v.end()); return v[std::ceil(p*v.size())-1];
}
void benchmark(const Path &model) {
    char chip[128]="Apple Silicon"; size_t len=sizeof(chip);
    if(sysctlbyname("machdep.cpu.brand_string",chip,&len,nullptr,0)) std::strcpy(chip,"Apple Silicon, chip identifier unavailable");
    std::printf("CPU: %s | 44100 Hz stereo | 512 frames = %.2f ms | 128 separator + %d restoration delay samples\n",
                chip,1000.*H/Rate,refine_delay_frames());
    std::puts("In-memory compute only. Audio-device, capture and playback buffering excluded. RTF = processing time / audio duration.");
    constexpr int warm=86, measured=1292;
    for(size_t setting=0;setting<2*names.size();++setting) {
        const int mode=setting/2;
        const float s=(setting%2==0) ? .75f : 1.f;
        auto init=Clock::now(); Pipeline pipe(model,mode,s,nullptr); double initMs=elapsed(init);
        std::vector<double> total,postTime; total.reserve(measured); postTime.reserve(measured);
        int missed=0;
        for(int packet=0;packet<warm+measured;++packet) {
            Stereo input;
            for(int i=0;i<H;++i) {
                double t=double(packet*H+i)/Rate;
                double voice=.13*std::sin(2*M_PI*154*t+.5*std::sin(2*M_PI*3*t))*(.6+.4*std::sin(2*M_PI*.8*t));
                double bass=.14*std::sin(2*M_PI*55*t)+.04*std::sin(2*M_PI*110*t);
                input[2*i]=voice+bass+.10*std::sin(2*M_PI*330*t);
                input[2*i+1]=voice+bass+.10*std::sin(2*M_PI*495*t);
            }
            auto tick=Clock::now(); pipe.process(input,INT64_MAX); double ms=elapsed(tick);
            if(packet>=warm) { total.push_back(ms); postTime.push_back(pipe.postTime); missed+=(ms>1000.*H/Rate); }
        }
        pipe.finish((warm+measured)*H);
        double durationMs=double(measured)*H/Rate*1000;
        std::printf("%-8s removal %3.0f%% | init %.0f ms | audio %.1f s | full RTF %.4f, p50/95/99 %.2f / %.2f / %.2f ms, over budget %d/%d | post RTF %.4f, p95/99 %.3f / %.3f ms | output RMS %.5f\n",
            names[mode],100*s,initMs,durationMs/1000,std::accumulate(total.begin(),total.end(),0.)/durationMs,
            quantile(total,.5),quantile(total,.95),quantile(total,.99),missed,measured,
            std::accumulate(postTime.begin(),postTime.end(),0.)/durationMs,
            quantile(postTime,.95),quantile(postTime,.99),std::sqrt(pipe.sum/(2*pipe.outputFrames)));
        std::fflush(stdout);
    }
}
Path modelPath() {
    char buf[4096]; uint32_t len=sizeof(buf);
    require(!_NSGetExecutablePath(buf,&len),"Executable path too long");
    return std::filesystem::canonical(buf).parent_path()/"vocals.onnx";
}
}
int main(int argc,char **argv) {
    try {
        if(argc==1 || (argc==2 && std::string(argv[1])=="--benchmark")) {
            benchmark(modelPath()); return 0;
        }
        if(argc==6 && std::string(argv[1])=="--render") {
            const int mode=modeFrom(argv[2]); std::string percent=argv[3]; size_t parsed=0;
            float gain=std::stof(percent,&parsed)/100.f;
            require(parsed==percent.size() && gain>=0 && gain<=1,"Strength must be a percentage from 0 to 100");
            Reader input(argv[4]); Writer output(argv[5],input.frames);
            Pipeline pipe(modelPath(),mode,gain,&output);
            Stereo packet; int64_t n=0;
            while(int count=input.read(packet)) { n+=count; pipe.process(packet,input.frames); }
            require(n==input.frames,"Audio file ended before the declared sample count");
            pipe.finish(n); output.finish();
            std::printf("Wrote %lld stereo frames, %.3f seconds at 44.1 kHz.\n",(long long)n,double(n)/Rate);
            return 0;
        }
        std::puts("RefineProbe --benchmark\nRefineProbe --render original|direct|flow|flow-zero|protected 0..100 input.wav output.wav");
        return argc==2 && std::string(argv[1])=="--help" ? 0 : 2;
    } catch(const std::exception &exc) { std::fprintf(stderr,"%s\n",exc.what()); return 1; }
}
