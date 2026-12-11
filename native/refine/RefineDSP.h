#pragma once
#ifdef __cplusplus
extern "C" {
#endif

// Stereo, 44.1 kHz, exactly 512 interleaved Float32 frames per buffer.
// Modes: 0 fixed delay, 1 regression, 2 seeded flow, 3 zero-latent flow,
// 4 zero-latent flow with learned instrumental protection.
typedef struct RefineDSP RefineDSP;
RefineDSP *refine_create(int mode);
void refine_destroy(RefineDSP *state);
void refine_reset(RefineDSP *state);
int refine_delay_frames(void);
// Return 0 (priming, outputs zero), 1 (aligned output), or -1 (invalid call).
// Optional delayedMix receives the time-aligned mix for applying a removal gain.
int refine_process_512(RefineDSP *state, const float *mix, const float *estimatedVoice,
                       float *correctedVoice, float *delayedMix);
// For file rendering, pad the input to a full 512, then drain until return 0.
int refine_finish_512(RefineDSP *state, float *correctedVoice, float *delayedMix);
#ifdef __cplusplus
}
#endif
