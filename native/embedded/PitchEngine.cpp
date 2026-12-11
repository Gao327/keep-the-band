#include "PitchEngine.h"
#include "../vendor/signalsmith/signalsmith-stretch.h"
#include <array>
#include <cstring>

namespace {
constexpr int channels = 2;
constexpr int interval = 512;
constexpr int window = 3072;
constexpr int fadeFrames = 441;  // 10 ms at 44.1 kHz
using Planes = std::array<std::array<float, interval>, channels>;
}

struct PitchEngine {
    signalsmith::stretch::SignalsmithStretch<float> stretch{42L};
    Planes input, shifted;
    std::array<float, interval * channels> stereo;
    bool active = false;
    int previousPitch = 0, warmFrames = 0, fade = 0;

    PitchEngine() { stretch.configure(channels, window, interval); }
    int latency() const { return stretch.inputLatency() + stretch.outputLatency(); }

    bool process(const char *src, char *dst, size_t frames, int semitones, bool previouslyPlaying) {
        if (!active && semitones) {
            stretch.reset();
            previousPitch = 0;
            // During playback keep passing the original audio until the wet path
            // has real history. At cold start the selected key applies immediately.
            warmFrames = previouslyPlaying ? latency() : 0;
            fade = previouslyPlaying ? 0 : fadeFrames;
            active = true;
        }
        if (semitones && semitones != previousPitch) {
            stretch.setTransposeSemitones(static_cast<float>(semitones));
            previousPitch = semitones;
        }
        while (frames) {
            if (!active) {
                std::memcpy(dst, src, frames * channels * sizeof(float));
                break;
            }
            const int n = static_cast<int>(std::min(frames, static_cast<size_t>(interval)));
            const size_t bytes = n * channels * sizeof(float);
            // Swift Data can have byte alignment. Copy once per block before using float pointers.
            std::memcpy(stereo.data(), src, bytes);
            for (int i = 0; i < n; ++i) {
                input[0][i] = stereo[2 * i];
                input[1][i] = stereo[2 * i + 1];
            }
            stretch.process(input, n, shifted, n);
            for (int i = 0; i < n; ++i) {
                if (semitones && warmFrames) {
                    --warmFrames;
                    continue;
                }
                fade = semitones ? std::min(fade + 1, fadeFrames) : std::max(fade - 1, 0);
                if (fade == 0) continue;
                const float mix = static_cast<float>(fade) / fadeFrames;
                for (int ch = 0; ch < channels; ++ch) {
                    float &dry = stereo[2 * i + ch];
                    dry = (fade == fadeFrames) ? shifted[ch][i] : dry + mix * (shifted[ch][i] - dry);
                }
            }
            std::memcpy(dst, stereo.data(), bytes);
            src += bytes;
            dst += bytes;
            frames -= n;
            if (semitones == 0 && fade == 0) active = false;
        }
        return active;
    }
};

PitchEngine *pitch_create() {
    try { return new PitchEngine; } catch (...) { return nullptr; }
}

void pitch_destroy(PitchEngine *engine) { delete engine; }
void pitch_reset(PitchEngine *engine) { engine->active = false; }
size_t pitch_latency(const PitchEngine *engine) { return static_cast<size_t>(engine->latency()); }

int pitch_process(PitchEngine *engine, const void *input, void *output, size_t frames,
                  int semitones, bool previously_playing) {
    if (!engine || !input || !output || semitones < -12 || semitones > 12) return -1;
    try {
        return engine->process(static_cast<const char *>(input), static_cast<char *>(output),
                               frames, semitones, previously_playing) ? 1 : 0;
    } catch (...) { return -1; }
}
