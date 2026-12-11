# Keep the Band · 留伴

English · [简体中文](README.md)

Turn down the vocals while a song plays in your usual browser or music player on an Apple Silicon Mac. The app works from the final stereo mix. All audio processing runs on your Mac. The prebuilt app needs neither Python nor a virtual audio driver.

[Download the macOS app](https://github.com/Gao327/keep-the-band/releases/download/v1.5.1/AccompanimentTap-macOS.zip) · [v1.5.1 release](https://github.com/Gao327/keep-the-band/releases/tag/v1.5.1)

## Play a song

The app follows your macOS language preference by default. In the window, use **Language / 语言** to choose **System default**, **English**, or **简体中文**. You can switch while a song is playing. The app remembers your choice the next time you open it.

1. On an **Apple Silicon Mac running macOS 14.2 or later**, unzip `AccompanimentTap-macOS.zip` and open `AccompanimentTap.app`.
2. Play a song in your browser or music player. Click **Start vocal removal** and allow system audio recording when macOS prompts you. Reopen the app if prompted. You can review the permission in **System Settings → Privacy & Security → Screen & System Audio Recording**.
3. Listen through your headphones or speakers. Click **Stop and restore original audio** or close the window to return to normal playback. While processing is active, the mix also includes notification sounds from other apps.

The app starts in **Fixed** mode with vocal removal at **75%** and output restoration off. During playback, choose **50%, 75%, or 100%** to control how much of the *estimated vocal signal* the app subtracts. If the drums or guitars lose too much presence, try the next lower setting. To sing in a more comfortable key, shift the pitch from **−12 to +12 semitones** while keeping the tempo.

To try **instrument protection** in 1.5, set **Output restoration (experimental)** to **Generative (instrument protection)** before starting. Pick an instrumental passage that leads into a vocal line. Play it twice from the same point, with restoration on and off, keeping volume, removal strength, and pitch fixed. Restoration adds about **0.30 seconds** of lookahead.

## How the audio is processed

1. **Capture system audio.** A macOS Core Audio tap captures playback from other apps and excludes Keep the Band’s own output. The inference worker receives 44.1 kHz stereo audio in packets of 512 frames.
2. **Estimate the vocals.** StemgenRT’s standalone ONNX vocal model processes 128 frames at a time and carries the network state into the next step. The app delays the original mix by 128 frames to align it with the estimate, then subtracts the selected fraction of the vocals. The **Per segment** and **Segment + timbre** modes can adapt the estimate using recent spectral and stereo features. [Upstream StemgenRT project](https://github.com/sweetspotsoundsystem/stemgen-rt) · [Native separator](native/embedded/VocalEngine.c)
3. **Decide when to preserve the instruments.** Experimental restoration analyzes 12 frequency bands in each 1,024-frame short-time Fourier transform window. A four-step conditional flow model estimates how much of the initial accompaniment and vocal estimate to mix back into each band. The 1.5 protection model uses spectral features from the current frame and the 24 frames on either side to predict a removal coefficient from 0 to 1. At zero, the aligned original stereo samples pass through directly. At one, the full corrected vocal estimate is subtracted. Intermediate values give a smooth transition. The model trains on both full vocal mixes and instrument-only stems. For the instrument-only examples, its target is the original audio. [Restoration experiments](RESTORATION.en.md) · [Instrument protection training and implementation](IDENTITY.en.md)
4. **Shift pitch and play.** At the original key, the result goes straight to playback. When you change the key, Signalsmith Stretch processes both stereo channels together before the app sends the signal to the current output device. Pitch shifting adds about 70 milliseconds of buffering. [Pitch shifter](native/embedded/PitchEngine.cpp)

## Results for 1.5

The evaluation used all **50 songs** in the `test/` directory of the SiSEC18-MUS short-excerpt release. Each excerpt lasts about 6.8 seconds, for a total of 340 seconds. Each song was processed twice, once as a full mix with vocals and once as clean accompaniment made by summing the drums, bass, and other instrumental stems. Separately, 32 training songs were used to fit the protection model and 8 to calibrate it. Earlier versions also reported results on these 50 test songs. [Dataset and download](https://zenodo.org/records/3270814) · [Per-song results](results/identity_paired.json)

All results below use fixed mode at **100% removal in the original key**. Signal-to-distortion ratio (SDR) measures how closely the output waveform matches the reference accompaniment. Higher is better. The reported dB gains are medians of differences calculated separately for each song.

| Test | Comparison | Result |
| --- | --- | --- |
| Instrument fidelity on clean accompaniment | 1.5 instrument protection vs. 1.4 generative restoration | **+3.10 dB**. 49 excerpts improved and 1 tied. The 95% bootstrap interval across songs was +1.62 to +7.26 dB. |
| Instrument fidelity on clean accompaniment | 1.5 instrument protection vs. restoration off | **+0.29 dB**. 32 excerpts improved and 18 got worse. |
| Accompaniment fidelity and residual vocals on full mixes | 1.5 instrument protection vs. 1.4 generative restoration | Median change in accompaniment SDR was about **0.00 dB**. Coherent vocal leakage increased by more than 0.1 dB on 2 excerpts. The largest increase was 0.31 dB. |
| Sample-for-sample agreement on clean accompaniment | 1.5 output vs. original accompaniment | 59.25% of stereo sample frames passed through directly. **1,464 of 3,400** complete 100-millisecond windows matched sample for sample. None of the 50 excerpts matched throughout. |

In 50 transition tests with two seconds of vocals, vocal removal activated in 49. Of those, 44 returned to low processing strength within two seconds after the vocals ended. The median recovery time for those 44 was **715 milliseconds**. In separate tests, sustained, center-panned melodies played by synthesized flute, alto saxophone, and trumpet could still be mistaken for vocals and attenuated. These measurements compare waveforms from short excerpts. Blind listening tests have yet to be run. [Transitions and limitations](IDENTITY.en.md) · [Solo instrument tests](results/identity_solos.json)

## M1 compatibility and M2 Max performance

The app targets the arm64 instruction set supported by the base M1 and requires macOS 14.2 or later. Compute times were measured on an **M2 Max CPU**. At 100% vocal removal with instrument protection enabled, the 99th-percentile processing time was **2.64 milliseconds** across 1,292 packets of 512 frames each. Every packet met its **11.61-millisecond** deadline in this run. The measurement includes separation, restoration, and mixing. End-to-end playback latency also includes lookahead, system audio capture, and device buffering. [Raw benchmark log](results/identity_native_m2_max.txt)

Sustained playback on a base M1 still needs testing on that hardware. To benchmark your Mac, unzip the benchmark tool and double-click `Test-on-this-Mac.command`. In the `protected` row, check p99 and the number of packets that ran over budget. The tool can also render your own WAV files at matched removal strengths for comparison. [Download the benchmark tool](https://github.com/Gao327/keep-the-band/releases/download/v1.5.1/AccompanimentRefineProbe-macOS.zip) · [Benchmark and rendering commands](native/refine/README.en.md)

## Build and test from source

On an Apple Silicon Mac, install the Xcode Command Line Tools and a native arm64 build of Python 3.12 or later. Run the following commands from the repository root. The initial download of Python dependencies and upstream vocal weights requires internet access. The build script verifies the model’s SHA-256 digest.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python stem.py fetch models/vocals.onnx
./native/build.sh --embedded
open native/build/AccompanimentTap.app
```

In the same virtual environment, run the tests for separation, strength changes, pitch shifting, within-song adaptation, and instrument protection.

```sh
python -m unittest discover -v
app=native/build/AccompanimentTap.app/Contents/MacOS/AccompanimentTap
"$app" --self-test
"$app" --pitch-self-test
"$app" --adaptive-self-test
"$app" --restoration-self-test
```

Training and per-song evaluation require FFmpeg and separately downloaded stems. [1.5 training and evaluation commands](IDENTITY.en.md) · [1.4 restoration model comparisons](RESTORATION.en.md) · [Earlier Python separation experiments](RESEARCH.en.md) · [Benchmark results across versions](RESULTS.en.md)

SiSEC 2018 describes the background to music separation evaluation. DiCoSe studies diffusion and consistency distillation for restoring audio after separation. The real-time experiments in this repository use a small conditional flow model to adjust frequency-band gains. The numbers above come from this project’s evaluations. [SiSEC 2018 paper](https://arxiv.org/abs/1804.06267) · [DiCoSe paper](https://arxiv.org/abs/2412.06965)

## License

The project’s original Swift, C/C++, and Python code is licensed under **MIT**. The upstream StemgenRT vocal model and the adaptive, restoration, and instrument-protection parameters distributed here use **CC BY-NC-SA 4.0**. This includes the `.npz` files and weight constants embedded in C++ headers. The bundled weights are for noncommercial use. When redistributing them, retain the credits and license, identify any changes, and share adapted weights under the same terms. The repository provides dataset sources and per-track credits. Obtain the training recordings from their original distributors. [Code license](LICENSE) · [Weights license](native/licenses/CC-BY-NC-SA-4.0.txt) · [Upstream weights notice](native/licenses/WEIGHTS-LICENSE.md) · [Credits and third-party components](native/licenses/ATTRIBUTION.txt)
