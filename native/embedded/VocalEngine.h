#pragma once
#include <stddef.h>

typedef struct VocalStream VocalStream;

// Each stream advances in groups of four 128-frame hops (44.1 kHz stereo).
VocalStream *vocal_create(const char *model_path, char *error, size_t size);
int vocal_process(VocalStream *stream, const void *interleaved_input,
                  void *interleaved_backing, float removal, char *error, size_t size);
// mode 0 = manual, 1 = local reliability, 2 = local plus running spectral profile.
int vocal_process_adaptive(VocalStream *stream, const void *interleaved_input,
                           void *interleaved_backing, float removal, int mode,
                           char *error, size_t size);
// Optional stereo component buffers receive the delayed input and the selected,
// time-aligned vocal before the removal slider is applied.
int vocal_process_components(VocalStream *stream, const void *interleaved_input,
                             void *interleaved_backing, float removal, int mode,
                             float *aligned_mix, float *selected_voice, char *error, size_t size);
void vocal_reset(VocalStream *stream);
void vocal_destroy(VocalStream *stream);
