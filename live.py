"""Live stereo routing through a virtual input and a separate physical output.

On macOS, set the song player's output (or the system output) to BlackHole
2ch alone, then choose BlackHole as input and your headphones as output here.
A multi-output device that also plays the unprocessed mix will double it.
After use, restore your normal output in System Settings. This module does
not change any system settings. Wired headphones simplify latency testing.
"""

from collections import deque
from time import sleep


class _Timeline:
    """Bounded input/output handoff with a fixed playout deadline for each block."""

    def __init__(self, delay):
        self.delay = delay
        self.inputs = deque(maxlen=delay + 1)
        self.outputs = deque(maxlen=delay + 1)
        self.pending_output = None
        self.epoch = 0
        self.first_in_epoch = 0
        self.next_sequence = 0
        self.played = 0
        self.missed = 0

    def capture(self, block, discontinuity=False):
        sequence = self.next_sequence
        if discontinuity:
            self.epoch += 1
            self.first_in_epoch = sequence
            self.inputs.clear()
        # The callback is the sole producer. deque drops the oldest block on
        # overload. The consumer detects it via the sequence number.
        self.inputs.append((self.epoch, sequence, block))
        self.next_sequence += 1
        return sequence

    def output_due(self, sequence):
        due = sequence - self.delay
        if due < self.first_in_epoch:
            return None
        while True:
            packet = self.pending_output
            if packet is None:
                try:
                    packet = self.outputs.popleft()
                except IndexError:
                    self.missed += 1
                    return None
            self.pending_output = None
            result_sequence, block = packet
            if result_sequence < due:
                continue
            if result_sequence == due:
                self.played += 1
                return block
            # The worker can complete a later block first after an input gap.
            self.pending_output = packet
            self.missed += 1
            return None


def list_devices():
    """Return sounddevice's numbered hardware list."""
    import sounddevice as sd

    return str(sd.query_devices())


def stream_live(processor_factory, input_device, output_device, *,
                blocksize=512, queue_blocks=4, samplerate=44100):
    """Run until Ctrl-C; return callback, deadline and reset counts.

    processor_factory() returns a stateful processor accepting contiguous
    (blocksize, 2) float32 samples and returning the same shape. Cache model
    sessions outside this factory so resetting after a gap is inexpensive.
    queue_blocks reserves a fixed number of callbacks before output is due.
    A missed deadline plays silence; a late block is never played out of order.
    """
    import numpy as np
    import sounddevice as sd

    if samplerate != 44100 or blocksize <= 0 or blocksize % 128 or queue_blocks < 1:
        raise ValueError("Use 44100 Hz, a positive multiple of 128 frames, and at least one queue block.")
    if input_device == output_device:
        raise ValueError("Choose distinct input and output devices to avoid feedback.")
    source = sd.query_devices(input_device, "input")
    sink = sd.query_devices(output_device, "output")
    if source["hostapi"] != sink["hostapi"]:
        raise ValueError("Input and output must use the same host audio API.")
    if "blackhole" in sink["name"].casefold():
        raise ValueError("Choose headphones or speakers as output. BlackHole is the input.")
    sd.check_input_settings(device=input_device, channels=2, dtype="float32", samplerate=samplerate)
    sd.check_output_settings(device=output_device, channels=2, dtype="float32", samplerate=samplerate)

    process = processor_factory()
    timeline = _Timeline(queue_blocks)
    input_xruns = output_xruns = 0
    previous_epoch = previous_sequence = None
    resets = skipped = 0

    def callback(indata, outdata, frames, _time, status):
        nonlocal input_xruns, output_xruns
        input_gap = bool(status.input_overflow or status.input_underflow)
        input_xruns += int(input_gap)
        output_xruns += int(bool(status.output_overflow or status.output_underflow))
        sequence = timeline.capture(indata.copy(), discontinuity=input_gap)
        result = timeline.output_due(sequence)
        if result is None:
            outdata.fill(0)
        else:
            outdata[:] = result

    try:
        with sd.Stream(device=(input_device, output_device), channels=(2, 2),
                       samplerate=samplerate, blocksize=blocksize, dtype="float32",
                       callback=callback, latency="low") as stream:
            while stream.active:
                try:
                    epoch, sequence, block = timeline.inputs.popleft()
                except IndexError:
                    sleep(0.0005)
                    continue
                if previous_sequence is None:
                    skipped += sequence
                else:
                    missing = sequence - previous_sequence - 1
                    if missing or epoch != previous_epoch:
                        process = processor_factory()
                        resets += 1
                        skipped += missing
                previous_epoch, previous_sequence = epoch, sequence
                result = np.asarray(process(block), dtype=np.float32)
                if result.shape != (blocksize, 2) or not np.isfinite(result).all():
                    raise ValueError("Processor returned an invalid stereo audio block.")
                # Own the samples, since processors may return a reusable scratch buffer.
                timeline.outputs.append((sequence, result.copy()))
            raise RuntimeError("The audio stream stopped unexpectedly. Check the selected devices.")
    except KeyboardInterrupt:
        pass
    return {"captured_blocks": timeline.next_sequence, "played_blocks": timeline.played,
            "missed_output_deadlines": timeline.missed, "skipped_input_blocks": skipped,
            "state_resets": resets, "input_xruns": input_xruns, "output_xruns": output_xruns}
