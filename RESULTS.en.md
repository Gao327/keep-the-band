# M2 Max experimental results · 2026-12-11

English · [简体中文](RESULTS.md)

## Within-song adaptation in 1.3

All three modes use the same frozen vocal separation network. Fixed mode subtracts the estimated vocals at the selected strength. Segment mode splits the sum and difference of the stereo channels into four complementary frequency bands, doing this separately for the vocal estimate and the remaining accompaniment. Recent energy and stereo distribution determine how much to subtract in each band. Segment + timbre mode also tracks the energy ratios of the four bands during earlier vocal-dominant passages, using an exponential decay of about two seconds. When it has too little evidence for a timbre reference, it falls back to the segment result. The reference describes the acoustics of the current recording. The system has no voiceprint database or labels for lead vocals, backing vocals, breaths or sibilants.

The two adaptive modes were fitted on 40 training excerpts of about 6.8 seconds each, all from MedleyDB songs in the MUSDB18 training split. Testing used another 50 excerpts with separate stems. Each song began with an empty state and its own timbre reference. For a given base strength, the evaluation used the reference stems to match the level of the residual vocal projection across modes on each song. The target waveform was the original accompaniment plus the original vocals at that matched level. The table compares the modes song by song at a base strength of 75%. A positive change means the waveform is closer to the target than the baseline used for that comparison.

| Mode | Median residual vocal level relative to the original, before matching | Median change in the reconstruction score vs. fixed mode, after matching | Songs better than fixed mode |
|---|---:|---:|---:|
| Fixed | −6.95 dB | Baseline | — |
| Segment | −6.84 dB | −0.034 dB | 20/50 |
| Segment + timbre | −6.85 dB | −0.033 dB | 20/50 |

At the same residual vocal level, segment + timbre improved on segment mode for 19 songs, scored lower on 15 and tied on 16. The median difference was 0.000 dB. Of the 50 excerpts, 34 had vocals prominent enough to build a reference. The two adaptive modes produced identical output on the remaining 16. These excerpt-level waveform scores do not establish whether either mode sounds better over a full song. The evaluation did not test performance by singer identity. Fixed mode remains the default. Both adaptive modes can be compared during playback from the app window without a microphone or additional lookahead. [Per-song data](results/adaptive.json) · [Timbre reference coverage](results/adaptive_profile_support.json) · [Training summary](results/adaptive_training.json)

To reproduce the evaluation, download the MUSDB18-7-STEMS release described in the [README](README.en.md) and obtain the project's pinned ONNX model. Then run the following commands.

```bash
python prepare_musdb7.py --zip ~/Downloads/MUSDB18-7-STEMS.zip --out data13 --train-list native/licenses/Adaptive-training-tracks.txt
python adaptive.py --train data13/train.json --model models/vocals.onnx --cache run/adaptive-train --header native/embedded/AdaptiveWeights.h --metadata run/adaptive-training.json
python evaluate_adaptive.py --manifest data13/test.json --model models/vocals.onnx --out run/adaptive-eval.json --jobs 2
```

The optional `--stem-directory` argument points to the extracted `test` directory and adds separate metrics for drums, bass and other instruments. The `AccompanimentTap --adaptive-self-test` software test runs without an audio device.

## Vocal reduction strength and lookahead in 1.1

The app defaults to 75% strength. All three settings use the same model output. After time alignment, the app subtracts 50%, 75% or 100% of the estimated vocals from the original mix. Changes in strength use a 10-millisecond gain ramp and require no additional audio buffering.

For each of 50 mixtures with separate stems, we fitted the output at each strength to the clean accompaniment and vocals jointly by least squares. We measured how the amplitude of each component changed relative to the original mix. The table reports medians across songs. The accompaniment level summarizes a whole excerpt. A particular guitar note, snare hit or frequency band may lose more.

| Strength | Residual vocals in the mixture | Accompaniment in the mixture |
|---|---:|---:|
| 50% | −3.98 dB | −0.31 dB |
| 75% | −6.95 dB | −0.47 dB |
| 100% | −11.52 dB | −0.63 dB |

A separate experiment varied the number of future frames available to each correction while holding the model weights, correction model parameter count and training excerpts fixed. We fitted each setting on 20 excerpts and tested it on the same 50 excerpts. Accompaniment SDR measures waveform error against the reference accompaniment. Higher is better. Each difference below was computed on the same excerpt before taking the median across all 50 excerpts.

| Extra lookahead | Mixture accompaniment SDR vs. the same correction model with zero lookahead | Mixture accompaniment SDR vs. the app at 100% | Instrument-only fidelity vs. the app at 100% |
|---|---:|---:|---:|
| 0 ms | 0.000 dB | +0.011 dB | −6.63 dB |
| 23 ms | +0.003 dB | +0.017 dB | −5.99 dB |
| 93 ms | +0.036 dB | +0.045 dB | −4.58 dB |
| 186 ms | +0.046 dB | +0.044 dB | −3.37 dB |

Each experimental correction model also required about 8.7 milliseconds for spectral framing. Including the original model's roughly 2.9 milliseconds of alignment delay, the four settings required 11.61, 34.83, 104.49 and 197.37 milliseconds, respectively. Playback incurs additional computation, device and scheduling delays. Lookahead gave this correction model little improvement on mixtures, and the model removed more of the desired signal on instrument-only inputs. Version 1.1 uses the original low-latency model.

With the dataset prepared, the following commands rerun the experiments from the project directory.

```bash
python strength_study.py --manifest data7/test.json --model models/vocals.onnx --out strengths.json
python latency_study.py --data data7 --model models/vocals.onnx --cache run/latency-cache --out latency.json
```

The full metrics and per-song results are available for the [strength experiment](results/strength_study.json) and the [lookahead correction experiment](results/latency_study.json).

### One forward and one backward separation pass

We also ran the same frozen model backward over a short window of actual future audio and averaged its vocal estimate with the forward estimate, giving each equal weight. Playback used 100% vocal reduction throughout, with a 128-sample crossfade between blocks. Each setting used a fixed reverse-window width, with zero padding beyond the permitted lookahead. Input wait time runs from the start of a block until all required input arrives. Inference and playback add further delay.

With an output block every 1,024 samples, the standard forward baseline scored 10.638 dB across 50 songs. Collecting 26, 49, 119 or 212 milliseconds of audio per block gave median paired changes in accompaniment SDR of −4.386, −4.211, −2.867 and −0.289 dB against that baseline. The respective counts of songs that improved were 0, 0, 2 and 10. Collecting an extra 186 milliseconds improved the bidirectional method by 4.059 dB over its shortest setting. Even the longest setting beat standard forward separation on only 10/50 songs. [Per-song results for short blocks](results/bidirectional_study.json)

For output blocks of 4,096 samples, we evaluated excerpts 3, 8, …, 48 in the test manifest. None of these 10 excerpts had been used to choose the wider block size. The settings required 96, 282 and 467 milliseconds of input. Compared song by song with the current app at 100%, the median changes in accompaniment SDR were −3.206, −1.372 and −0.029 dB, with 0, 2 and 5 excerpts improving, respectively. Within the bidirectional method, 467 milliseconds improved on 96 milliseconds by 2.989 dB. Compared with the model already in the app, waiting almost half a second gave no consistent benefit. [Per-song results for wider blocks](results/bidirectional_music.json)

Each setting was replayed in a single process on a 6.8-second excerpt on the M2 Max. The 212-millisecond short-block setting took 1.65 seconds to process 1 second of audio. The 467-millisecond wide-block setting took 0.98 seconds, and standard forward separation in the same run took 0.16 seconds. With the machine otherwise idle, the wide-block setting finished all 74 blocks on time. Under parallel load, all 74 missed their deadlines. The real-time factor covers processing time only and excludes system capture and the output device.

```bash
python bidirectional_study.py data7/test.json --step 1 --output short-tiles.json
python bidirectional_music.py data7/test.json --output wide-tiles.json
```

For context, Séchet and colleagues raised the algorithmic latency of streaming HT-Demucs on MUSDB18-HQ from 23 to 93 milliseconds and reported an increase in vocal SDR from 6.90 to 8.49 dB. They measured a real-time factor of 0.89 on an NVIDIA RTX 5080. Their table evaluates vocal estimates and uses a different model, hardware and dataset version. [Paper and Table 1](https://arxiv.org/pdf/2609.35397)

## Model comparisons in 1.0

On an Apple M2 Max with 64 GB of memory, we reproduced the upstream vocal output with the actual ONNX weights and tested two changes. The single vocal branch remains the default, with channel swapping available as an optional enhancement. The fitted FIR filter typically scored lower in the per-song comparison on these data and is disabled by default.

## 50 song excerpts held out from this fit

We used the STEMS release of [SiSEC18-MUS 7s](https://zenodo.org/records/3270814). Of the 94 available training excerpts, we took the first 20 by alphabetical filename. Testing used all 50 excerpts in the test directory, one per song. Each decoded to 300,032 stereo samples at 44.1 kHz, or about 6.803 seconds. The training audio totaled 136.07 seconds and the test audio 340.17 seconds. The dataset's creators selected excerpts based on source activity.

To construct each input mixture, we decoded the separately AAC-encoded drum, bass, other-instrument and vocal stems and summed them at unity gain. The reference accompaniment was the sum of the first three stems. All modes received identical inputs. We fixed the FIR ridge regression coefficient at 0.01, fitted the filter once using the 20 training excerpts and the single-branch estimates, and reused those parameters across test modes. We reset state at the start of every test song, flushed the tail and compensated for the fixed delay of the inference graph.

| Mode | Baseline | Median paired change in accompaniment SDR | Excerpts improved | 25th and 75th percentiles of the change |
|---|---|---:|---:|---:|
| Channel-swap ensemble | Single vocal branch | +0.0437 dB | 38/50 | +0.0085, +0.0793 dB |
| Learned filter | Identity filter with matched delay | −0.0171 dB | 17/50 | −0.0726, +0.0309 dB |
| Channel-swap ensemble + learned filter | Single vocal branch | +0.0119 dB | 30/50 | −0.0507, +0.0836 dB |
| Channel-swap ensemble + learned filter | Channel-swap ensemble alone | −0.0174 dB | 17/50 | −0.0731, +0.0244 dB |

The primary metric is 10 × log10(reference accompaniment energy / error energy), computed on the full excerpt waveform without gain fitting. The table reports the median of the within-song differences. Subtracting the separately calculated median scores for two versions can give a different result. The maximum absolute score difference between the identity filter and the single branch was below 0.000001 dB, confirming time alignment through the additional analysis and synthesis stages. Only 3 of the 50 excerpts contained regions meeting both conditions for the instrument-only metric, with silent vocals and active accompaniment. That subset is too small to characterize instrumental interludes. We did not evaluate blind listening, sustained full-song playback or generalization across genres. The upstream model card covers StemgenRT's own training history and use of the official test set. Here, “held out” refers specifically to fitting our postprocessor.

[musdb7_paired.json](results/musdb7_paired.json) contains per-song scores, null entries for unavailable metrics and computation time for each song. Running [prepare_musdb7.py](prepare_musdb7.py) writes `inventory.json` to the selected output directory with the data order, decoder and per-file hashes for that run. For the quality evaluation, 4 processes handled different songs in parallel, and the combined mode ran in a separate pass. Use the single-process benchmark to assess inference headroom.

We also checked the channel-swap ensemble on [4 public 15-second demo excerpts](https://yunqiyunqili.github.io/realtime-vocal-separation/). It improved on 3/4 excerpts, with a paired median change of +0.0408 dB. The authors applied the same gain to all stems within each song and encoded the mixture and reference vocals separately as MP3, so the resulting reference accompaniment is approximate. These four songs also appear in the main test set, whose denominator remains 50. The publisher selected these excerpts for vocal activity. They do not provide an independent replication. [Per-song results](results/four_demo_excerpts.json)

## Alignment and timing

We compared the standalone vocal branch sample by sample against 8 upstream PyTorch reference inputs. All lengths passed (1, 127, 128, 129, 255, 256, 257 and 16521 samples), with maximum absolute error of 3.05 × 10⁻⁸ against the upstream tolerance of 10⁻⁵. Another 11 automated tests cover independent state for swapped channels, alignment, partial final blocks, identity filtering, training data identity, evaluation and handling dropped blocks in the real-time queue.

The timing setup was an M2 Max with 64 GB of memory, macOS 27.0 and ONNX Runtime 1.31.1 on CPU, using single-threaded sessions with one inference at a time. Each mode warmed up for 256 steps, then ran for 8,192 steps on the same stereo noise generated with a fixed seed. Each step processed 128 samples with a budget of 2.902 ms. The timer covered the model and postprocessing, excluding the sound card, device scheduling, drivers and playback. An over-budget step in this table does not by itself establish that a listener would hear a dropout.

| Mode | Median time | P99 | Steps over budget |
|---|---:|---:|---:|
| Single vocal branch | 0.460 ms | 0.591 ms | 0/8192 |
| Channel-swap ensemble | 0.937 ms | 1.262 ms | 7/8192 |
| Learned filter | 0.537 ms | 0.738 ms | 0/8192 |
| Both combined | 1.021 ms | 1.441 ms | 18/8192 |

An earlier independent run also timed the single branch and the channel-swap ensemble for 8,192 steps each. Their P99 times were 0.665 and 1.408 ms, with 0 and 19 steps over budget, respectively. Desktop scheduling affects tail latency. BlackHole was absent on the test machine, so the evaluation did not cover the full path from player through a virtual audio device to headphones or include listening scores. To rerun the single-process benchmark, use the command below. [Full timing results](results/m2_max_cpu.json)

```bash
python benchmark.py --model models/vocals.onnx --head run/head.npz
```
