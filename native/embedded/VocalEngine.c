#include "VocalEngine.h"
#include "AdaptiveVocal.h"
#include "onnxruntime_c_api.h"
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { HOP = 128, CHANNELS = 2, STATE_COUNT = 4, IO_COUNT = 5, RAMP_FRAMES = 441 };
static const char *const INPUTS[] = {
    "audio_chunk", "vocals_audio_history", "vocals_local_hidden",
    "vocals_global_hidden", "vocals_spectral_numerator_tail"
};
static const char *const OUTPUTS[] = {
    "separated_chunk", "next_vocals_audio_history", "next_vocals_local_hidden",
    "next_vocals_global_hidden", "next_vocals_spectral_numerator_tail"
};
static const int64_t SHAPES[][4] = {{1,2,896,0}, {2,20,96,0}, {2,1,192,0}, {1,1,2,128}};
static const size_t RANKS[] = {3,3,3,4};
static const size_t STATE_SIZES[] = {1792,3840,384,256};

struct VocalStream {
    const OrtApi *api;
    OrtEnv *env;
    OrtSessionOptions *options;
    OrtSession *session;
    OrtMemoryInfo *memory;
    OrtValue *audio, *vocals;
    OrtValue *states[2][STATE_COUNT];
    float *history[2][STATE_COUNT];
    float in[CHANNELS*HOP], out[CHANNELS*HOP], delayed[CHANNELS*HOP];
    int bank;
    bool primed;
    float removal;
    int mode;
    AdaptiveVocal *adaptive;
};

static int status_ok(const OrtApi *api, OrtStatus *status, char *error, size_t size) {
    if (status == NULL) return 1;
    snprintf(error, size, "%s", api->GetErrorMessage(status));
    api->ReleaseStatus(status);
    return 0;
}

void vocal_destroy(VocalStream *s) {
    if (!s) return;
    adaptive_vocal_destroy(s->adaptive);
    const OrtApi *api = s->api;
    if (api) {
        if (s->audio) api->ReleaseValue(s->audio);
        if (s->vocals) api->ReleaseValue(s->vocals);
        for (int b = 0; b < 2; b++) {
            for (int i = 0; i < STATE_COUNT; i++) {
                if (s->states[b][i]) api->ReleaseValue(s->states[b][i]);
                free(s->history[b][i]);
            }
        }
        if (s->memory) api->ReleaseMemoryInfo(s->memory);
        if (s->session) api->ReleaseSession(s->session);
        if (s->options) api->ReleaseSessionOptions(s->options);
        if (s->env) api->ReleaseEnv(s->env);
    }
    free(s);
}

VocalStream *vocal_create(const char *path, char *error, size_t size) {
    const OrtApi *api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!api) { snprintf(error, size, "ONNX Runtime C API v%d unavailable", ORT_API_VERSION); return NULL; }
    VocalStream *s = calloc(1, sizeof(*s));
    if (!s) { snprintf(error, size, "Insufficient memory"); return NULL; }
    s->api = api;
    s->adaptive = adaptive_vocal_create();
    if (!s->adaptive) {
        snprintf(error, size, "Insufficient adaptation memory");
        vocal_destroy(s);
        return NULL;
    }
    const int64_t audio_shape[] = {1,2,HOP}, vocal_shape[] = {1,1,2,HOP};
#define CHECK(call) do { if (!status_ok(api, (call), error, size)) goto failed; } while (0)
    CHECK(api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "AccompanimentTap", &s->env));
    CHECK(api->DisableTelemetryEvents(s->env));
    CHECK(api->CreateSessionOptions(&s->options));
    CHECK(api->SetSessionExecutionMode(s->options, ORT_SEQUENTIAL));
    CHECK(api->SetIntraOpNumThreads(s->options, 1));
    CHECK(api->SetInterOpNumThreads(s->options, 1));
    CHECK(api->SetSessionGraphOptimizationLevel(s->options, ORT_ENABLE_ALL));
    CHECK(api->AddSessionConfigEntry(s->options, "session.intra_op.allow_spinning", "0"));
    CHECK(api->AddSessionConfigEntry(s->options, "session.inter_op.allow_spinning", "0"));
    CHECK(api->AddSessionConfigEntry(s->options, "mlas.disable_kleidiai", "1"));
    CHECK(api->CreateSession(s->env, path, s->options, &s->session));
    CHECK(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &s->memory));
    CHECK(api->CreateTensorWithDataAsOrtValue(s->memory, s->in, sizeof s->in, audio_shape, 3,
                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &s->audio));
    CHECK(api->CreateTensorWithDataAsOrtValue(s->memory, s->out, sizeof s->out, vocal_shape, 4,
                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &s->vocals));
    for (int b = 0; b < 2; b++) {
        for (int i = 0; i < STATE_COUNT; i++) {
            s->history[b][i] = calloc(STATE_SIZES[i], sizeof(float));
            if (!s->history[b][i]) { snprintf(error, size, "Insufficient model-state memory"); goto failed; }
            CHECK(api->CreateTensorWithDataAsOrtValue(s->memory, s->history[b][i], STATE_SIZES[i] * sizeof(float),
                                                      SHAPES[i], RANKS[i], ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &s->states[b][i]));
        }
    }
#undef CHECK
    return s;
failed:
    vocal_destroy(s);
    return NULL;
}

void vocal_reset(VocalStream *s) {
    for (int b = 0; b < 2; b++)
        for (int i = 0; i < STATE_COUNT; i++)
            memset(s->history[b][i], 0, STATE_SIZES[i] * sizeof(float));
    memset(s->delayed, 0, sizeof s->delayed);
    adaptive_vocal_reset(s->adaptive);
    s->bank = 0;
    s->primed = false;
}

int vocal_process(VocalStream *s, const void *input, void *output, float removal, char *error, size_t size) {
    return vocal_process_adaptive(s, input, output, removal, 0, error, size);
}

int vocal_process_adaptive(VocalStream *s, const void *input, void *output, float removal, int mode,
                           char *error, size_t size) {
    return vocal_process_components(s, input, output, removal, mode, NULL, NULL, error, size);
}

int vocal_process_components(VocalStream *s, const void *input, void *output, float removal, int mode,
                             float *aligned_mix, float *selected_voice, char *error, size_t size) {
    if (!(removal >= 0 && removal <= 1)) {
        snprintf(error, size, "Removal gain must be between zero and one");
        return 0;
    }
    if (mode < 0 || mode > 2) {
        snprintf(error, size, "Unknown vocal adaptation mode");
        return 0;
    }
    // The control is sampled once per 512-frame packet. Each 10 ms ramp fits in one packet.
    const float previous = s->primed ? s->removal : removal;
    const int previousMode = s->primed ? s->mode : mode;
    // memcpy supports arbitrary Data slice alignment at the Swift boundary.
    float source[CHANNELS*HOP], backing[CHANNELS*HOP];
    for (int hop = 0; hop < 4; hop++) {
        size_t offset = hop * sizeof source;
        memcpy(source, (const char *)input + offset, sizeof source);
        for (int t = 0; t < HOP; t++) {
            s->in[t] = source[t*2];
            s->in[HOP+t] = source[t*2+1];
        }
        const OrtValue *ins[IO_COUNT] = {s->audio};
        OrtValue *outs[IO_COUNT] = {s->vocals};
        for (int i = 0; i < STATE_COUNT; i++) {
            ins[i+1] = s->states[s->bank][i];
            outs[i+1] = s->states[1-s->bank][i];
        }
        if (!status_ok(s->api, s->api->Run(s->session, NULL, INPUTS, ins, IO_COUNT,
                                            OUTPUTS, IO_COUNT, outs), error, size)) return 0;
        // Upstream's recurrent vocal estimate refers to the PREVIOUS audio hop.
        float local[CHANNELS*HOP], profiled[CHANNELS*HOP];
        const float *estimates[] = {s->out, local, profiled};
        // Keep both controllers warm while manually mixing so switching never
        // erases the recent profile or introduces extra alignment latency.
        if (s->primed)
            adaptive_vocal_process(s->adaptive, s->delayed, s->out, local, profiled);
        else {
            memset(backing, 0, sizeof backing);
            if (selected_voice) memset(selected_voice + hop * CHANNELS * HOP, 0, sizeof source);
        }
        if (aligned_mix) memcpy(aligned_mix + hop * CHANNELS * HOP, s->delayed, sizeof source);
        for (int t = 0; s->primed && t < HOP; t++) {
            int frame = hop * HOP + t + 1;
            float gain = removal;
            if (previous != removal && frame < RAMP_FRAMES)
                gain = previous + (removal - previous) * ((float)frame / RAMP_FRAMES);
            for (int ch = 0; ch < CHANNELS; ++ch) {
                const int p = ch*HOP + t, i = t*CHANNELS + ch;
                float voice = estimates[mode][p];
                if (mode != previousMode && frame < RAMP_FRAMES) {
                    float old = estimates[previousMode][p];
                    voice = old + (voice-old) * ((float)frame / RAMP_FRAMES);
                }
                backing[i] = s->delayed[i] - gain*voice;
                if (selected_voice) selected_voice[hop * CHANNELS * HOP + i] = voice;
            }
        }
        if (output) memcpy((char *)output + offset, backing, sizeof backing);
        memcpy(s->delayed, source, sizeof source);
        s->bank = 1-s->bank;
        s->primed = true;
    }
    s->removal = removal;
    s->mode = mode;
    return 1;
}
