# Keep the Band 1.4 output restoration experiment

English · [简体中文](RESTORATION.md)

This page documents the controls, listening comparison, and reproduction steps for version 1.4. In version 1.5, the app’s generative mode became “Generative (instrument protection)” (生成式（乐器保护）). The standalone tool can still reproduce the 1.4 output with `flow-zero`. [Instrument protection in 1.5](IDENTITY.en.md)

We trained a small post-processing model locally on an M2 Max and compiled its weights into the Apple Silicon player. Playback takes the stereo mix from a music player. Training and evaluation use clean stems, and the app bundles the models and runtime needed for inference. The same arm64 build targets M1 Macs running macOS 14.2 or later. We measured performance on an M2 Max. Real-time headroom and end-to-end device latency still need to be measured on a base M1.

## Compare the modes by ear

Extract `AccompanimentTap-macOS.zip` and open `AccompanimentTap.app`. Choose Fixed (固定), set vocal removal to 100%, and leave the song in its original key. Under Experimental output restoration (输出修复（实验）), choose Off (关闭) and click Start vocal removal (开始去人声). Note the start time of a chorus. Click Stop and restore original audio (停止并恢复原声), choose another restoration mode, and replay the chorus from the same point. Keep the system volume, player volume, output device, and removal strength the same. If you normally listen at 75%, repeat the comparison at that setting. [System audio permissions and app instructions](README.en.md)

| App setting | What you hear | Mode in the research tool |
| --- | --- | --- |
| Off (关闭, default) | The separated backing track plays directly. | `original` |
| Regression (回归) | A neural network predicts the gain correction for each frequency band in one pass. | `direct` |
| Generative (生成式) | A network trained with flow matching takes four steps from zero, giving a repeatable result. | `flow-zero` |

The listening example, `vocal-repair-preview.flac`, uses Karissa Hobbs’s *Let’s Go Fishin’*. It plays the same passage (00:33–00:43 in the song) three times at 100% vocal removal. Off starts at 0.0 seconds, Regression at 10.5 seconds, and the app’s Generative mode at 21.0 seconds. Listen for the drums and bass dropping in level when the vocals enter, and for traces of the voice at the ends of phrases. This example covers one song. The original recording and this edit are distributed under CC BY-NC-SA 4.0. [Original recording](https://freemusicarchive.org/music/Karissa_Hobbs/Age_of_Flowers/09_Lets_Go_Fishin/) · [License](https://creativecommons.org/licenses/by-nc-sa/4.0/)

The preview was rendered offline. During live playback, the first 128 silent samples from the separator also enter the spectral analysis, which shifts the start of the analysis windows slightly. For both restoration modes, the loudness over the entire offline excerpt matched that of the corresponding playback-aligned render to 0.01 LUFS.

## Measure real-time headroom on an M1 or render a WAV file

Extract the standalone tool, `AccompanimentRefineProbe-macOS.zip`, and double-click `Test-on-this-Mac.command`. It runs the full separator and restoration pipeline on your Mac with a synthetic signal. Each 512-frame audio packet has a processing budget of 11.61 milliseconds. The `full` measurement includes separation, post-processing, and mixing. Check `p99` and the number of packets that missed their deadline. Playback through speakers also incurs system capture, scheduling, and device buffering delays. The prebuilt tool runs offline without Python or a virtual audio driver. [Standalone tool guide](native/refine/README.en.md) · [Native M2 Max benchmark log](results/restoration_native_m2_max.txt)

To render a listening sample, open a terminal in the extracted tool directory and replace `input.wav` with your own 44.1 kHz stereo PCM WAV file. The `75` in these commands sets the vocal removal percentage. The outputs are 32-bit floating-point WAV files, sample-aligned with the input and of the same length.

```sh
./RefineProbe --render original 75 input.wav fixed.wav
./RefineProbe --render direct 75 input.wav direct.wav
./RefineProbe --render flow-zero 75 input.wav flow-zero.wav
./RefineProbe --render flow 75 input.wav sampled-flow.wav
```

The last command starts from a smooth Gaussian noise field with a fixed seed so you can compare initialization methods. The app’s Generative mode starts from zero.

## Models and results

The frozen StemgenRT separator estimates the vocals. Subtracting that estimate from the mix yields the initial backing track. The post-processor uses a 1,024-sample window with a 512-sample hop. Across 12 frequency bands, it measures each stem’s energy and stereo distribution, and the correlation between the two stems. It also uses feature averages over the preceding and following 24 frames. From these features, it predicts how much of the initial backing track and estimated vocals to mix back in. The corrections are limited to ±0.25, shared by the left and right channels, smoothed, and reconstructed in the time domain with overlap-add. The model cannot recover instrumental details that are completely absent from the available signals.

Direct regression and conditional flow matching use the same input features, targets, network size, and training excerpts. Each network has 3,554 parameters. The regression network predicts the target correction directly. The flow model learns the velocity from noise toward the target correction and uses four Euler integration steps at inference. With native packet-by-packet playback, both methods introduce an alignment offset of 12,800 samples (about 290 milliseconds). Collecting the first complete output packet takes 13,312 input samples (about 302 milliseconds). The separator adds its own 128-sample alignment delay, about 2.9 milliseconds.

We compared the methods on 50 held-out short excerpts, pairing results by song. The generative model initialized with fixed-seed noise scored lower on backing-track waveform SDR than the regression model of the same size. The zero-initialized flow performed closer to regression. The models had different effects on level deviations, spectral error, and damage to clean instrumentals. These measurements did not support enabling generative restoration by default. The sampled and zero-initialized flow modes share the same weights. A linear baseline, `level`, applies up to ±2 dB of gain correction to the backing track as a whole. The short excerpts do not capture loudness changes over a full song, and we have no blind listening scores. [Per-song results, metrics, and a second sampling seed](results/restoration_paired.json)

With the player’s startup alignment and 100% vocal removal, the median per-song SDR difference between zero-initialized restoration and Off was +0.033 dB. When fed clean backing tracks on their own, fidelity fell on 48/50 excerpts, with a median per-song change of −3.25 dB. The interquartile range of short-term level deviations increased by 0.008 dB at 100% removal and decreased by 0.006 dB at 75% removal. Both confidence intervals for the differences crossed zero. Each render ended at the excerpt boundary. During continuous playback, the rest of the song supplies the following audio.

## Reproduce training and evaluation on an M2 Max

Run the commands in the extracted source directory with an Apple Silicon–native Python 3.12 or later and FFmpeg installed. Download `MUSDB18-7-STEMS.zip` from the SiSEC18-MUS release and place it in `~/Downloads`. Training uses 40 MedleyDB excerpts licensed under CC BY-NC-SA from the official train split, totaling 272.14 seconds. The track list also fixes their order. All 50 excerpts from the test split are used for independent evaluation. Summing the stems at unity gain produces mixtures with sample-aligned references. Once the model, dependencies, and dataset have been downloaded, training and evaluation can run offline. [Dataset release](https://github.com/sigsep/sigsep-mus-db/releases/tag/v0.4.0) · [Track credits](native/licenses/Adaptive-training-tracks.txt) · [Weight sources and licensing](native/licenses/ATTRIBUTION.txt)

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python stem.py fetch models/vocals.onnx
python prepare_musdb7.py --zip ~/Downloads/MUSDB18-7-STEMS.zip \
  --train-list native/licenses/Adaptive-training-tracks.txt --out data7-cc
```

First, use the frozen separator to produce sample-aligned vocal estimates for the 40 training tracks. Both neural networks and the level baseline use these files. The commands below read the paths from `train.json`, reset the model state for each song, and save the estimates at their original floating-point levels.

```sh
python - <<'PY'
import json
from pathlib import Path
from study import estimate_training_shard

root = Path('data7-cc')
rows = json.loads((root / 'train.json').read_text())['train']
paths = [{k: root / row[k] for k in ('mix', 'estimate')} for row in rows]
estimate_training_shard((Path('models/vocals.onnx'), paths))
PY

mkdir -p run-restoration
python flow_postfilter.py --train data7-cc/train.json \
  --separator models/vocals.onnx --cache run-restoration/cache \
  --weights run-restoration/pilot.npz --report run-restoration/training.json
python level_study.py --train data7-cc/train.json --weights run-restoration/level.json
```

Each network trains for 2,400 steps. The released parameters and training record are available for comparison. On the M2 Max CPU, generating the vocal estimates from an empty cache and training the neural networks took about 47 seconds. With aligned estimates already available, feature extraction and training both networks together took about 2.2 seconds. These timings exclude downloads, decoding, and evaluation on the 50 test songs. [Training record](results/flow_training_pilot.json)

The command below evaluates the two newly trained networks and the bundled `results/level_weights.json` baseline. Omit `--post-model` and `--training-report` to evaluate the bundled neural networks. The test feeds in clean backing tracks separately to measure damage to instruments when no vocals are present. For mixes with vocals, it also compares accompaniment quality at matched levels of residual vocals, so a system cannot raise its score simply by retaining more of the original singer.

```sh
python evaluate_restoration.py --manifest data7-cc/test.json --jobs 2 \
  --post-model run-restoration/pilot.npz --training-report run-restoration/training.json \
  --second-seed 20261212 --live-worker-alignment --out run-restoration/paired.json
```

## Build the player and test tool from source

Run the following commands from the same source directory after preparing `.venv`, fetching the upstream ONNX weights, and installing the Xcode Command Line Tools. The native code uses the bundled weight headers. The build produces `native/build/AccompanimentTap.app` and `native/build/AccompanimentRefineProbe/`.

```sh
./native/build.sh --embedded
./native/refine/build.sh
ditto -c -k --keepParent native/build/AccompanimentRefineProbe AccompanimentRefineProbe-macOS.zip
```

To audition your own weights, copy the trained `pilot.npz` to `models/flow-postfilter-pilot.npz` in a development copy of the source. Run `python native/refine/export_weights.py` to update `native/refine/FlowWeights.h`, then rebuild.
