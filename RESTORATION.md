# 伴奏 1.4 输出修复实验

[English](RESTORATION.en.md) · 简体中文

本文记录 1.4 的界面、试听与复现步骤。1.5 将播放器中的生成式模式更新为「生成式（乐器保护）」。独立工具中 `flow-zero` 仍可复现 1.4 输出。[1.5 乐器保护实验](IDENTITY.md)

本实验用 M2 Max 在本地训练小型后处理器，再将权重编入 Apple Silicon 播放程序。播放时只需播放器输出的立体声。训练和评测会用到干净分轨，App 已内置推理需要的模型和运行库。M1 可以使用同一份 arm64 构建，要求 macOS 14.2 或更高版本。本次性能实测使用 M2 Max，基础款 M1 的实时余量和设备端延迟仍待真机验证。

## 在播放器中试听

解压 `AccompanimentTap-macOS.zip`，打开 `AccompanimentTap.app`。先选「固定」、100% 去人声、原调，将「输出修复（实验）」设为「关闭」，点击「开始去人声」。记下一段副歌的起点。点「停止并恢复原声」，选择另一种修复，再从同一处重播。保持系统音量、播放器音量、输出设备和强度一致。日常用 75% 时，也可以在这个强度下做同样的比较。[系统音频权限和应用说明](README.md)

| App 选项 | 实际处理 | 研究工具中的名称 |
| --- | --- | --- |
| 关闭（默认） | 直接播放分离后的伴奏 | `original` |
| 回归 | 神经网络一次预测每个频带的增益修正 | `direct` |
| 生成式 | 经过流匹配训练的网络从零初值迭代四步，结果可重复 | `flow-zero` |

`vocal-repair-preview.flac` 使用 Karissa Hobbs 的 *Let’s Go Fishin’*，三次播放同一段 00:33–00:43，去人声强度均为 100%。文件 0.0 秒开始是「关闭」，10.5 秒开始是「回归」，21.0 秒开始是 App 的「生成式」。可听鼓和贝斯在人声进入时是否下沉，以及句尾的人声残留。这是单曲示例。原录音及这段剪辑按 CC BY-NC-SA 4.0 分发。[原录音](https://freemusicarchive.org/music/Karissa_Hobbs/Age_of_Flowers/09_Lets_Go_Fishin/) · [许可](https://creativecommons.org/licenses/by-nc-sa/4.0/)

这段试听使用离线渲染。播放器把分离器启动时的 128 个静音采样也送入频谱分析，窗的起点略有差别。在这段试听中，两种修复各自与播放端对齐版本的整段响度相同，精度为 0.01 LUFS。

## 在 M1 上测实时余量或导出 WAV

解压独立工具 `AccompanimentRefineProbe-macOS.zip`，双击 `Test-on-this-Mac.command`。它用合成信号在本机运行完整分离和修复计算。每个 512 帧音频包有 11.61 毫秒的计算预算，`full` 包含分离、后处理和混音。查看 `p99` 和超时包数。扬声器实播还要计入系统采集、调度和音频设备缓冲。预编译工具可以离线运行，无需虚拟驱动或 Python。[工具说明](native/refine/README.zh.md) · [M2 Max 原生实测日志](results/restoration_native_m2_max.txt)

如要导出自己的试听段，在终端进入解压后的工具目录，将 `input.wav` 换成自己的 44.1 kHz 双声道 PCM WAV。命令里的 `75` 是去人声百分比。输出为与输入采样数对齐的 32 位浮点 WAV。

```sh
./RefineProbe --render original 75 input.wav fixed.wav
./RefineProbe --render direct 75 input.wav direct.wav
./RefineProbe --render flow-zero 75 input.wav flow-zero.wav
./RefineProbe --render flow 75 input.wav sampled-flow.wav
```

最后一行从一个固定种子的平滑高斯噪声场开始采样，可供研究不同的初始化方式。App 的「生成式」从零开始。

## 模型及结果

冻结的 StemgenRT 输出人声估计。将它从混音中减去得到初始伴奏。后处理器以 1,024 个采样为窗，每 512 个采样更新一次。它观察 12 个频带内的声部能量、立体声分布和两声部相关性，以及前后各 24 帧的均值，分别预测初始伴奏和估计人声应混回多少。每个修正系数限制在 ±0.25，左右声道共享，再平滑并叠加回时域。已有信号完全缺失的乐器细节超出这个模型的重建能力。

直接回归和条件流匹配用相同的输入特征、目标、网络尺寸和训练片段，每个网络有 3,554 个参数。回归直接学习目标修正量。流模型学习从噪声到目标修正量的变化速度，推理固定用四步 Euler 积分。两种设置在原生逐包播放中都引入 12,800 个采样的对齐偏移（约 290 毫秒）。按收齐首个输出包计，需要 13,312 个输入采样（约 302 毫秒）。原分离器另外有 128 个采样的对齐延迟，约 2.9 毫秒。

独立的 50 个短片段按歌曲配对评测。固定种子采样的生成式模型在伴奏波形 SDR 上弱于同规模回归。零初值流与回归更接近。各模型对电平偏差、频谱误差和纯伴奏损伤的影响不同，实测没有支持将生成式路径设为默认。采样式和零初值流共享一套权重。另有一个只对整体伴奏作 ±2 dB 增益修正的线性对照，评测中记为 `level`。这些短选段未覆盖整首歌的响度变化，也没有盲听分数。[逐曲结果、指标与第二个采样种子](results/restoration_paired.json)

按播放器的起始对齐方式重算，100% 去声时，零初值生成修复相对关闭的逐曲 SDR 差异中位数为 +0.033 dB。单独输入纯伴奏时，48/50 段的保真度下降，逐曲差异中位数为 −3.25 dB。短时音量偏差的四分位距在 100% 档增加 0.008 dB，在 75% 档减少 0.006 dB，两档差异的置信区间均跨零。文件末端按短片段边界处理，连续播放整首歌时会有后续音乐。

## 在 M2 Max 上复现训练和测试

在解压后的源码目录运行。需要 Apple Silicon 原生 Python 3.12 或以上、FFmpeg。下载 SiSEC18-MUS 发行包 `MUSDB18-7-STEMS.zip` 放在 `~/Downloads`。训练只读取官方 train 集内的 40 个 MedleyDB CC BY-NC-SA 短片段，共 272.14 秒，名单同时固定了顺序。test 集的全部 50 个片段用于独立评测。分轨按单位增益求和构造混音，以获得采样对齐的参考。取得模型、依赖和数据后，训练与评测均可断网运行。[数据发行包](https://github.com/sigsep/sigsep-mus-db/releases/tag/v0.4.0) · [逐曲署名](native/licenses/Adaptive-training-tracks.txt) · [权重来源与许可](native/licenses/ATTRIBUTION.txt)

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python stem.py fetch models/vocals.onnx
python prepare_musdb7.py --zip ~/Downloads/MUSDB18-7-STEMS.zip \
  --train-list native/licenses/Adaptive-training-tracks.txt --out data7-cc
```

先用冻结的分离器为 40 首训练曲目生成逐采样对齐的人声估计。两种神经网络和电平对照共用这些文件。以下命令从 `train.json` 中读取路径，每首重置模型状态，保存原始浮点电平。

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

神经网络各训练 2,400 步。对照本次发布的参数和训练记录，可读取 [flow_training_pilot.json](results/flow_training_pilot.json)。在实测 M2 Max CPU 上，从清空人声估计缓存到神经网络训练完成约 47 秒。已有对齐估计时，两种神经网络和特征提取合计约 2.2 秒。以上时间不含下载、解码或 50 首评测。

下方命令使用刚训练的两套神经网络和随包的 `results/level_weights.json` 做评测。省略 `--post-model` 和 `--training-report` 可改用随包神经网络。测试会把纯伴奏另作输入，检查原本没有歌声时对乐器的损伤。对有歌声的混音，另按相同人声残留强度比较伴奏，避免仅因多保留原唱而提高评分。

```sh
python evaluate_restoration.py --manifest data7-cc/test.json --jobs 2 \
  --post-model run-restoration/pilot.npz --training-report run-restoration/training.json \
  --second-seed 20261212 --live-worker-alignment --out run-restoration/paired.json
```

## 从源码编译播放程序和测试工具

在已准备 `.venv`、上游 ONNX 权重和 Xcode 命令行工具的同一目录运行。原生代码使用随包的权重头文件。产物分别在 `native/build/AccompanimentTap.app` 和 `native/build/AccompanimentRefineProbe/`。

```sh
./native/build.sh --embedded
./native/refine/build.sh
ditto -c -k --keepParent native/build/AccompanimentRefineProbe AccompanimentRefineProbe-macOS.zip
```

若要试听自己训练的权重，将生成的 `pilot.npz` 放在开发用副本的 `models/flow-postfilter-pilot.npz`，运行 `python native/refine/export_weights.py` 更新 `native/refine/FlowWeights.h`，再重新编译。
