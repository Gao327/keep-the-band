#pragma once
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PitchEngine PitchEngine;

PitchEngine *pitch_create(void);
void pitch_destroy(PitchEngine *engine);
void pitch_reset(PitchEngine *engine);
size_t pitch_latency(const PitchEngine *engine);

// Receives and returns the same number of stereo Float32 frames at 44.1 kHz.
// Returns 1 while the shifter is active, 0 after fading back to dry, -1 on failure.
int pitch_process(PitchEngine *engine, const void *input, void *output, size_t frames,
                  int semitones, bool previously_playing);

#ifdef __cplusplus
}
#endif
