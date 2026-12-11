# Benchmark accompaniment restoration on Apple Silicon

English · [简体中文](README.zh.md)

Unzip the download and double-click `Test-on-this-Mac.command`. The tool generates a stereo test signal and runs the full vocal separation and restoration pipeline on the CPU. It runs offline on an Apple Silicon Mac (arm64) with macOS 14.2 or later. The model is bundled, and no audio driver or Python installation is required. If macOS blocks the ad hoc–signed executable, verify where you downloaded it from, then check **System Settings → Privacy & Security** for the option to open it.

The benchmark runs each of five modes at both 75% and 100% vocal removal. Each run warms up on about 1 second of audio, then measures 15 seconds. At 512 frames per packet, the processing budget is about 11.61 milliseconds per packet.

- `full` measures the separation model, post-processing, and mixing. `post` covers the work from the end of separation through mixing.
- The real-time factor (RTF) is processing time divided by audio duration. An RTF of 1.0 means that processing takes as long as the audio itself. Lower values leave more time to spare.
- `p95` and `p99` are the processing times within which 95% and 99% of packets finish. To assess capture, audio-device and playback buffering, or sound quality, test with actual playback.

To render your own 44.1 kHz stereo PCM WAV file, run these commands in Terminal from the extracted folder.

```sh
./RefineProbe --render original 75 input.wav fixed.wav
./RefineProbe --render direct 75 input.wav direct.wav
./RefineProbe --render flow-zero 75 input.wav flow-zero.wav
./RefineProbe --render protected 75 input.wav protected.wav
```

The value after the mode name is the vocal removal percentage, from 0 to 100. Use the same strength and playback volume when comparing renders.

| Mode | What it does |
| --- | --- |
| `original` | Uses the original separator. |
| `direct` | Applies a deterministic regression model after separation. |
| `flow-zero` | Applies the four-step generative restoration introduced in version 1.4. |
| `protected` | Corresponds to **生成式（乐器保护）** (“Generative with instrument protection”) in the version 1.5 app. After the same generative model runs, a second model estimates how much vocal signal to subtract from the current passage. When it identifies clean instruments, it passes through the time-aligned original audio. |
| `flow` | Uses a fixed random seed for reproducible sampling. Compare it with `flow-zero` to hear the effect of sampling. |

The restoration stage looks ahead by 24 spectral frames. Including overlap-add synthesis, its streaming delay is 12,800 samples (about 290 milliseconds), in addition to the original separator's 128-sample delay. When rendering a file, the tool pads the end, trims the delay, and writes exactly the original number of samples. It preserves levels in a 32-bit floating-point WAV. Choose a new output filename for each render because the tool leaves existing files intact.

The `licenses` folder in the download contains credits and licensing information for the upstream model, derived weights, training clips, and runtime libraries.
