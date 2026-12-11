#include "AdaptiveVocal.h"
#include "AdaptiveWeights.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { HOP = 128, CHANNELS = 2, BANDS = 4, CROSSOVERS = 3, SCALES = 2 };
static const double FLOOR_POWER = 1e-12;

struct AdaptiveVocal {
    double crossover[CROSSOVERS], decay[SCALES];
    double mixLP[CHANNELS][CROSSOVERS], voiceLP[CHANNELS][CROSSOVERS];
    double voicePower[SCALES][CHANNELS][BANDS], residualPower[SCALES][CHANNELS][BANDS];
    double gain[2][CHANNELS][BANDS];
    double profileDecay, support, shapeSum[BANDS];
};

void adaptive_vocal_reset(AdaptiveVocal *s) {
    memset(s, 0, sizeof(*s));
    const double frequencies[CROSSOVERS] = {350, 1600, 5500};
    for (int k = 0; k < CROSSOVERS; ++k)
        s->crossover[k] = -expm1(-2 * M_PI * frequencies[k] / 44100.0);
    s->decay[0] = exp(-HOP / (44100.0 * 0.045));
    s->decay[1] = exp(-HOP / (44100.0 * 0.8));
    s->profileDecay = exp(-HOP / (44100.0 * 2));
    for (int mode = 0; mode < 2; ++mode)
        for (int ch = 0; ch < CHANNELS; ++ch)
            for (int band = 0; band < BANDS; ++band) s->gain[mode][ch][band] = 1;
}

AdaptiveVocal *adaptive_vocal_create(void) {
    AdaptiveVocal *s = malloc(sizeof(*s));
    if (s) adaptive_vocal_reset(s);
    return s;
}

void adaptive_vocal_destroy(AdaptiveVocal *s) { free(s); }

// Adjacent differences telescope back to the input with unity gain. All four
// components use the same output time, without allocating a lookahead buffer.
static void split(double x, double *memory, const double *crossover, double *bands) {
    double previous = 0;
    for (int k = 0; k < CROSSOVERS; ++k) {
        memory[k] += crossover[k] * (x - memory[k]);
        bands[k] = memory[k] - previous;
        previous = memory[k];
    }
    bands[BANDS - 1] = x - previous;
}

void adaptive_vocal_process(AdaptiveVocal *s, const float *mix, const float *neural,
                            float *local, float *profiled) {
    double voice[BANDS][CHANNELS][HOP];
    double voiceSum[CHANNELS][BANDS] = {{0}}, residualSum[CHANNELS][BANDS] = {{0}};
    for (int i = 0; i < HOP; ++i) {
        const double ml = mix[2*i], mr = mix[2*i+1], vl = neural[i], vr = neural[HOP+i];
        const double x[CHANNELS] = {(ml+mr)*0.5, (ml-mr)*0.5};
        const double v[CHANNELS] = {(vl+vr)*0.5, (vl-vr)*0.5};
        for (int ch = 0; ch < CHANNELS; ++ch) {
            double xb[BANDS], vb[BANDS];
            split(x[ch], s->mixLP[ch], s->crossover, xb);
            split(v[ch], s->voiceLP[ch], s->crossover, vb);
            for (int b = 0; b < BANDS; ++b) {
                const double residual = xb[b] - vb[b];
                voice[b][ch][i] = vb[b];
                voiceSum[ch][b] += vb[b]*vb[b];
                residualSum[ch][b] += residual*residual;
            }
        }
    }

    double totalVocal = 0, totalResidual = 0;
    for (int ch = 0; ch < CHANNELS; ++ch) {
        for (int b = 0; b < BANDS; ++b) {
            for (int scale = 0; scale < SCALES; ++scale) {
                double decay = s->decay[scale], add = (1-decay)/HOP;
                s->voicePower[scale][ch][b] = s->voicePower[scale][ch][b]*decay + voiceSum[ch][b]*add;
                s->residualPower[scale][ch][b] = s->residualPower[scale][ch][b]*decay + residualSum[ch][b]*add;
            }
            totalVocal += s->voicePower[0][ch][b];
            totalResidual += s->residualPower[0][ch][b];
        }
    }

    double shape[BANDS], shapeSum = 0;
    for (int b = 0; b < BANDS; ++b) {
        shape[b] = sqrt(s->voicePower[0][0][b] + s->voicePower[0][1][b]);
        shapeSum += shape[b];
    }
    const double fraction = totalVocal / (totalVocal + totalResidual + FLOOR_POWER);
    const double trusted = totalVocal > 1e-6 && fraction >= 0.55 ? 1 : 0;
    const double supportWeight = fmin(1, s->support / 0.12);
    double result[2][CHANNELS][HOP] = {{{0}}};
    for (int b = 0; b < BANDS; ++b) {
        shape[b] /= shapeSum + FLOOR_POWER;
        // Score the current hop against a profile accumulated strictly before it.
        double profileBand = s->shapeSum[b] / (s->support + FLOOR_POWER);
        double profileShape = supportWeight * (profileBand - 0.25);
        double shapeDifference = supportWeight * (shape[b] - profileBand);
        double mid = s->voicePower[0][0][b];
        double centerFraction = mid / (mid + s->voicePower[0][1][b] + FLOOR_POWER);
        for (int ch = 0; ch < CHANNELS; ++ch) {
            double quick = s->voicePower[0][ch][b], slow = s->voicePower[1][ch][b];
            double quickFraction = quick / (quick + s->residualPower[0][ch][b] + FLOOR_POWER);
            double slowFraction = slow / (slow + s->residualPower[1][ch][b] + FLOOR_POWER);
            for (int mode = 0; mode < 2; ++mode) {
                const double *w = mode == 0 ? ADAPTIVE_LOCAL_WEIGHTS[ch][b] : ADAPTIVE_WEIGHTS[ch][b];
                double target = w[0] + w[1]*quickFraction + w[2]*slowFraction + w[3]*centerFraction
                              + w[4]*profileShape + w[5]*shapeDifference;
                target = fmin(1.35, fmax(0.25, target));
                double previous = s->gain[mode][ch][b], step = (target - previous) / HOP;
                for (int i = 0; i < HOP; ++i)
                    result[mode][ch][i] += (previous + (i+1)*step) * voice[b][ch][i];
                s->gain[mode][ch][b] = target;
            }
        }
        s->shapeSum[b] = s->profileDecay * s->shapeSum[b] + (1-s->profileDecay)*trusted*shape[b];
    }
    s->support = s->profileDecay * s->support + (1-s->profileDecay)*trusted;
    for (int i = 0; i < HOP; ++i) {
        local[i] = (float)(result[0][0][i] + result[0][1][i]);
        local[HOP+i] = (float)(result[0][0][i] - result[0][1][i]);
        profiled[i] = (float)(result[1][0][i] + result[1][1][i]);
        profiled[HOP+i] = (float)(result[1][0][i] - result[1][1][i]);
    }
}
