# Early vocal separation experiments in Python

English · [简体中文](RESEARCH.md)

These commands reproduce the version 1.0 experiments with stereo channel swapping and a complex finite impulse response (FIR) filter. Follow the [build instructions](README.en.md) to set up the environment and download the model. The experiments take 44.1 kHz stereo WAV files as input. FFmpeg can convert other formats. See the [measured results](RESULTS.en.md) or the separate [training and evaluation instructions](IDENTITY.en.md) for the instrument protection model in version 1.5.

```sh
python accompany.py render song.wav backing.wav --model models/vocals.onnx
python accompany.py render song.wav backing-swap.wav --model models/vocals.onnx --swap
```

## Modes to compare

| Command-line option | Algorithm | Sample alignment delay in the Python pipeline |
|---|---|---|
| Default | Estimate the vocals and subtract them from the previous block of the mix. | 128 samples (2.90 ms) |
| `--swap` | Run the same weights with two independent states, once on the original stereo input and once with the channels swapped. Swap the second estimate back, then average the estimates. | Same as default, with two inference passes per step |
| `--head identity` | Run the same spectral analysis, synthesis and buffering as the fitted filter, with the vocal correction fixed at zero. This provides a matched control. | 512 samples in total (11.61 ms) |
| `--head run/head.npz` | Apply a three-frame complex FIR filter with shared left and right coefficients to estimate a correction to the frozen separator’s vocal output. | Same as the identity filter |
| `--swap --head run/head.npz` | Apply the same filter to the averaged channel-swap estimate. | Same as the identity filter, with two model passes per step |

These delays are offsets between the input and output arrays. End-to-end latency at the headphones also includes computation and audio routing. The FIR filter uses three spectral frames, covering the current frame and its history. Analysis and reconstruction add 384 samples of delay. The model’s vocal estimate includes backing vocals. The program treats lead and backing vocals together.

## Reproduce the comparisons

The experiments use the public SiSEC18-MUS excerpts. Download `MUSDB18-7-STEMS.zip` from the [official release](https://github.com/sigsep/sigsep-mus-db/releases/tag/v0.4.0) and install FFmpeg. The commands below construct sample-aligned mixes from the stems, use 20 training excerpts in a fixed order, and run paired comparisons on all 50 test excerpts. Both training and inference can run on a CPU. [Dataset description and citation](https://zenodo.org/records/3270814)

```bash
python prepare_musdb7.py --zip ~/Downloads/MUSDB18-7-STEMS.zip --out data7
python study.py --data data7 --model models/vocals.onnx --run run --jobs 1
```

The outputs include the fitted filter at `run/head.npz` and per-song results in `run/report.json`. Increase `--jobs` to process songs in parallel. Parallel jobs affect inference timing, so use one process for latency comparisons and measure playback on the actual audio device separately.

The song is the unit of evaluation. The primary metric is waveform signal-to-distortion ratio (SDR) against the reference accompaniment, measured at the original level without fitting a gain. A separate metric measures passages where the original vocals are nearly silent and the accompaniment is audible, to check how much the filter alters the instruments. The metric returns `null` for songs with no qualifying passages.

**Training on your own stems.** For each song, prepare the mix and a sample-aligned isolated vocal track. Run `accompany.py render` with `--vocals-out estimate.wav` to save the original model’s vocal estimate at the same gain. Split the training and test sets by song so that excerpts from a recording stay together. The program detects identical files. Check manually for re-encoded or trimmed versions of the same recording.

```json
{"train":[{"mix":"train/song/mix.wav","estimate":"train/song/estimate.wav","vocals":"train/song/vocals.wav"}]}
```

```bash
python refiner.py train --manifest train.json --out my-head.npz
python evaluate.py --model models/vocals.onnx --manifest test.json --head my-head.npz --out scores.json
python -m unittest discover -v
```

Use `{"test":[{"id":"another-song","mix":"test/mix.wav","vocals":"test/vocals.wav"}]}` for the test manifest. The filter solves a regularized complex least-squares problem in each frequency bin, using three frames of the estimated vocals and the remaining accompaniment. Both stereo channels share coefficients, and the relative energy of the two sources sets the gate. The experiment runs without PyTorch, CUDA or the original model’s training checkpoint.
