#pragma once

// Exactly one aligned 128-frame stereo hop at 44.1 kHz. Mix uses interleaved
// samples and the neural estimate and returned estimates use planar L then R.
typedef struct AdaptiveVocal AdaptiveVocal;
AdaptiveVocal *adaptive_vocal_create(void);
void adaptive_vocal_reset(AdaptiveVocal *state);
void adaptive_vocal_destroy(AdaptiveVocal *state);
void adaptive_vocal_process(AdaptiveVocal *state, const float *mix,
                            const float *neural, float *local, float *profiled);
