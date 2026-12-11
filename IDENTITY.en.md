# Keep the Band 1.5 · Instrument protection

English · [简体中文](IDENTITY.md)

Unzip the app on an Apple Silicon Mac running macOS 14.2 or later. Before starting vocal removal, find **输出修复（实验）** (experimental output restoration) and choose **生成式（乐器保护）** (generative restoration with instrument protection). On first use, allow system audio recording when macOS prompts you. To compare modes, choose **固定** (fixed), set vocal removal to 100%, keep the original key, and replay the same intro and first vocal line at the same volume. Stop processing before switching restoration modes. Choose **关闭** (off) to return to the original low-latency separator.

## How the app preserves the original samples

The separator estimates the vocal signal. Version 1.4 refines that estimate with a four-step conditional flow model. Version 1.5 learns a coefficient between 0 and 1 that controls how much of the refined vocal estimate to subtract from the mix. At zero, the app sends the time-aligned left and right input samples directly to the output. At one, it applies the full 1.4 correction. The coefficient changes smoothly between successive spectral frames. If you transpose the song, the downstream pitch shifter changes the playback waveform.

The model measures energy, correlation, and stereo distribution for the estimated vocals and backing across 12 frequency bands. It combines information from the current spectral frame, the preceding 24 frames, and the following 24 frames into 60 inputs. Each training song supplies two examples. One uses the full mix with the original vocals, and the other uses only the instrumental stems. The separator starts from scratch on each input. For instrumental-only input, the training target is the original instrumental signal. For a vocal mix, the reference vocal and the separation error determine how much to subtract. During playback, the model needs only the player's stereo output. The weights file is 998 bytes. The model uses the existing lookahead of about 0.30 seconds, with a waveform alignment offset of 12,800 samples (about 290 ms).

The 40 licensed training recordings were split by artist. We fitted the new model on 32 tracks and used the other 8 to select the operating thresholds. The frozen 1.4 restoration model had previously trained on all 40. The 50 evaluation tracks were held out of fitting and threshold selection for this version. Earlier releases had already reported results on the same evaluation tracks. Two fitting runs produced identical weights files. The training report records the track assignments, training targets, and threshold-selection procedure. [Training report](results/identity_training.json) · [Training data credits](native/licenses/ATTRIBUTION.txt)

## When does 1.5 improve on the previous version?

We tested one roughly 6.8-second multitrack excerpt from each of 50 songs. Each excerpt was presented twice, first as a mix with the original vocals and then as instrumental backing alone. All comparisons used 100% vocal removal and the original key. For each input, all modes received the same audio and the same separator estimate. The dB differences below are medians of within-track differences. Higher waveform signal-to-distortion ratio (SDR) means less error relative to the reference backing.

| Comparison | Tracks | Result |
| --- | ---: | --- |
| Instrumental input, 1.5 vs. 1.4 generative restoration | 50 | SDR increased by 3.10 dB. It improved on 49 excerpts and stayed the same on 1. The 95% bootstrap interval, resampling tracks, was +1.62 to +7.26 dB. |
| Instrumental input, 1.5 vs. restoration switched off | 50 | SDR increased by 0.29 dB. It improved on 32 excerpts and declined on 18. |
| Mix with vocals, 1.5 vs. 1.4 generative restoration | 50 | The median difference in backing SDR was about 0 dB. On 2 excerpts, coherent vocal leakage increased by more than 0.1 dB. The largest increase was 0.31 dB. |
| Instrumental input, exact sample matches against the original backing | 50 | Across all tracks, 59.25% of stereo sample frames passed through unchanged. In 43.06% of complete 100 ms windows, both channels matched the original sample for sample. No entire excerpt matched exactly. |

With instrumental input, mixing more of the original back in naturally reduces waveform error. We also tested whether the app could suppress a returning vocal and how quickly instrument protection resumed after the singer stopped. In 50 continuous sequences of instrumental backing, two seconds of vocals, and instrumental backing again, the model detected the vocals in 49. In 44 of those 49 sequences, suppression fell to 10% or less within two seconds of vocal offset and stayed there for at least 20 ms. Among those 44, the median recovery time was 715 ms. This measures the model's response time. The fixed latency of the audio pipeline is additional. These measurements have not been evaluated in a blind listening test. [Per-track results and metric definitions](results/identity_paired.json)

We also rendered the same melody with seven center-panned, monophonic instrument sounds to test whether vibrato and sustained notes could be mistaken for vocals. About 90% of stereo sample frames passed through unchanged for piano and 95% for nylon-string guitar. For flute, alto saxophone, and trumpet, the passthrough fraction was close to zero. An exposed instrumental melody can still be heavily attenuated. These stress tests used a local synthesized sound bank. Results on recorded instruments may differ. [Results by instrument](results/identity_solos.json)

## Listening examples and the base M1

The listening file `vocal-identity-preview.flac` uses the same gain across versions of each recording, with vocal removal set to 100% for the processed versions. Each segment contains vocals only from 2 to 4.5 seconds. In one example, enabling instrument protection makes almost no difference. In the other, preservation briefly engages at the beginning. Recording sources and CC BY-NC-SA 3.0 credits accompany the audio.

| Track | Input mix | Restoration off | 1.4 generative | 1.5 instrument protection |
| --- | ---: | ---: | ---: | ---: |
| The Easton Ellises · Falcon 69 | 0 s | 7 s | 14 s | 21 s |
| The Easton Ellises · SDRNR (Baumi) | 28 s | 35 s | 42 s | 49 s |

The app and benchmark tool target arm64 and macOS 14.2. Training and native runtime validation took place on an M2 Max. At 100% vocal removal, the 99th-percentile time for separation, restoration, and mixing was 2.64 ms per packet, within the 11.61 ms packet budget. All 1,292 packets met their deadline. Playback on a base M1 has yet to be measured. To run the benchmark on your own Mac, unzip `AccompanimentRefineProbe-macOS.zip`, double-click `Test-on-this-Mac.command`, and read the `protected` row. System audio capture, output devices, and Bluetooth buffering add latency during playback. [Benchmark log](results/identity_native_m2_max.txt) · [Native vs. Python numerical comparison](results/identity_native_parity.json)

## Reproducing the results

Follow the [local setup and model download instructions](README.en.md) to install the dependencies and obtain `models/vocals.onnx`. Place the SiSEC18-MUS archive `MUSDB18-7-STEMS.zip` in your Downloads folder. The following commands fit the preservation model on the same training tracks and run the evaluation using the new weights. The source package includes the frozen 1.4 restoration weights.

```sh
python prepare_musdb7.py --zip ~/Downloads/MUSDB18-7-STEMS.zip \
  --train-list native/licenses/Adaptive-training-tracks.txt --out data7-cc
mkdir -p run-identity
python identity_guard.py --train data7-cc/train.json --cache run-identity/train-cache \
  --weights run-identity/guard.npz --report run-identity/train.json
python evaluate_identity.py --manifest data7-cc/test.json --guard run-identity/guard.npz \
  --training-report run-identity/train.json --out run-identity/paired.json
```

The solo-instrument tests use the DLS sound bank supplied with macOS. The source package includes the playback and scoring code. The sound bank and the recordings rendered from it are omitted from the package. To repeat the test with the published weights, run `python evaluate_identity_solos.py` from the project directory. To integrate your own weights, replace `models/identity-guard.npz` in a development copy, run `python native/refine/export_weights.py`, then run `native/build.sh --embedded` and `native/refine/build.sh`. In the standalone tool, `--render protected 100 input.wav output.wav` renders the 1.5 output, and `flow-zero` reproduces 1.4.
