"""44.1 kHz stereo WAV I/O. Keep float level and channel orientation intact."""
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def read_stereo(path):
    rate, data = wavfile.read(Path(path))
    if rate != 44100 or data.ndim != 2 or data.shape[1] != 2 or len(data) == 0:
        raise ValueError(f"{path}: expected a nonempty 44.1 kHz stereo WAV")
    if data.dtype.kind == "i":
        scale = float(-int(np.iinfo(data.dtype).min))
        audio = data.astype(np.float32) / scale
    elif data.dtype == np.uint8:
        audio = (data.astype(np.float32) - 128) / 128
    elif data.dtype.kind == "f":
        audio = data.astype(np.float32, copy=False)
    else:
        raise ValueError(f"{path}: unsupported WAV encoding {data.dtype}")
    if not np.isfinite(audio).all():
        raise ValueError(f"{path}: non-finite audio samples")
    return np.ascontiguousarray(audio, dtype=np.float32)


def write_stereo(path, audio):
    # Float WAV preserves levels above 0 dBFS for evaluation and null tests.
    wavfile.write(Path(path), 44100, np.asarray(audio, dtype=np.float32))
