"""Causal voice estimation and aligned, continuous stereo playback."""
from time import perf_counter_ns

import numpy as np


HOP = 128
RATE = 44100


class Separator:
    def __init__(self, model_path, swap=False, head=None, *, branch_factory=None):
        if branch_factory is None:
            from stem import StemVocal
            branch_factory = StemVocal
        self.original = branch_factory(model_path)
        self.flipped = self.original.fork() if swap else None
        self.refiner = None
        if head is not None:
            from refiner import RefinerWeights, StreamingRefiner
            weights = RefinerWeights.identity() if head == "identity" else RefinerWeights.load(head)
            self.refiner = StreamingRefiner(weights)
        self.delay_samples = self.original.delay_samples
        if self.refiner is not None:
            self.delay_samples += self.refiner.delay_samples

    def reset(self):
        self.original.reset()
        if self.flipped is not None:
            self.flipped.reset()
        if self.refiner is not None:
            self.refiner.reset()

    def step(self, audio):
        mixture, vocal = self.original.step(audio)
        if self.flipped is not None:
            _, reversed_vocal = self.flipped.step(np.ascontiguousarray(audio[:, ::-1]))
            vocal = (vocal + reversed_vocal[:, ::-1]) * np.float32(0.5)
        if self.refiner is not None:
            mixture, vocal = self.refiner.step(mixture, vocal)
        return mixture, vocal

    def playback(self, block, keep_voice=0.0):
        if len(block) % HOP:
            raise ValueError("Playback buffer must contain a whole number of model hops.")
        result = np.empty_like(block)
        for i in range(0, len(block), HOP):
            mix, voice = self.step(block[i:i + HOP])
            result[i:i + HOP] = mix - (1.0 - keep_voice) * voice
        return result


def render_array(separator, audio):
    """Replay the signal in order. Flush, remove graph delay, and preserve length."""
    if audio.ndim != 2 or audio.shape[1] != 2 or len(audio) == 0:
        raise ValueError("Input must be a nonempty stereo array.")
    separator.reset()
    delay = separator.delay_samples
    samples = len(audio)
    nhops = (samples + delay + HOP - 1) // HOP
    result = np.empty((nhops * HOP, 2), dtype=np.float32)
    timings = np.empty(nhops, dtype=np.float64)
    zeros = np.zeros((HOP, 2), dtype=np.float32)
    for index in range(nhops):
        start = index * HOP
        block = audio[start:start + HOP]
        if len(block) == 0:
            block = zeros
        elif len(block) != HOP:
            block = np.pad(block, ((0, HOP - len(block)), (0, 0)))
        tick = perf_counter_ns()
        _, vocal = separator.step(block)
        timings[index] = (perf_counter_ns() - tick) / 1e6
        result[start:start + HOP] = vocal
    return result[delay:delay + samples], timings
