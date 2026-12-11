# 早期 Python 分离实验

[English](RESEARCH.en.md) · 简体中文

以下命令复现 1.0 的左右声道交换和复数 FIR 对照。模型下载与环境准备见[构建说明](README.md)。实验以 44.1 kHz 立体声 WAV 为输入；可用 FFmpeg 转换其他音频格式。实测数据见 [RESULTS.md](RESULTS.md)。1.5 的保护模型另有[训练与评测步骤](IDENTITY.md)。

```sh
python accompany.py render song.wav backing.wav --model models/vocals.onnx
python accompany.py render song.wav backing-swap.wav --model models/vocals.onnx --swap
```

## 可比较的模式

| 命令选项 | 算法 | 此 Python 管线的样本对齐延迟 |
|---|---|---|
| 默认，无额外选项 | 只估算人声，再从上一块混音减去人声 | 128 个采样，2.90 ms |
| `--swap` | 两份独立状态共用相同权重。对原输入和交换左右声道的输入分别推理，换回并平均 | 同上，每步两次推理 |
| `--head identity` | 经过相同频谱分析、合成和队列，人声修正量固定为零，用于公平对比 | 总共 512 个采样，11.61 ms |
| `--head run/head.npz` | 共享双声道系数的三帧复数 FIR，在冻结的人声输出上估计一个修正量 | 同上 |
| `--swap --head run/head.npz` | 对交换集成后的估计应用同一个滤波器 | 同上，每步两次模型推理 |

这些数值是输入和输出数组之间的对齐偏移。耳机端到端延迟还包含计算与音频路由。三个 FIR 历史帧使用当前及过去频谱，分析和重建额外延迟 384 个采样。模型本身会生成背景人声的估计，本程序没有单独区分主唱与和声。

## 复现研究对照

研究数据为 SiSEC18-MUS 的公开短片段。使用 [官方发行包](https://github.com/sigsep/sigsep-mus-db/releases/tag/v0.4.0) 中的 `MUSDB18-7-STEMS.zip`；[数据说明与引用](https://zenodo.org/records/3270814)。先安装 FFmpeg。以下命令从各分轨构造严格对齐的混音，按固定顺序使用 20 个训练片段，然后对全部 50 个测试片段做配对比较。训练和推理均支持 CPU。

```bash
python prepare_musdb7.py --zip ~/Downloads/MUSDB18-7-STEMS.zip --out data7
python study.py --data data7 --model models/vocals.onnx --run run --jobs 1
```

输出包括拟合后的 `run/head.npz` 和逐曲 `run/report.json`。将 `--jobs` 提高可并行处理不同歌曲。并行运行会干扰推理耗时，做延迟对比请使用单进程，并另测实际音频设备。评测按歌曲计数，主指标是伴奏相对于参考伴奏的波形 SDR，保留原电平，无增益拟合。另统计原人声近于静音且伴奏有声的片段，观察滤波器有没有误伤乐器。没有相应区段时指标返回 null。

**使用自己的训练分轨。** 每首歌准备混音和样本级对齐的干净人声，使用 `accompany.py render` 的 `--vocals-out estimate.wav` 保存原模型的人声估计，保持同一增益。训练文件和测试文件按歌曲划分，避免同一录音的不同片段跨集合。程序能识别完全相同的文件，但重新编码或剪裁后的同源音频需要人工排除。

```json
{"train":[{"mix":"train/song/mix.wav","estimate":"train/song/estimate.wav","vocals":"train/song/vocals.wav"}]}
```

```bash
python refiner.py train --manifest train.json --out my-head.npz
python evaluate.py --model models/vocals.onnx --manifest test.json --head my-head.npz --out scores.json
python -m unittest discover -v
```

测试清单用 `{"test":[{"id":"another-song","mix":"test/mix.wav","vocals":"test/vocals.wav"}]}`。滤波器按频点解带正则项的复数最小二乘，使用预测人声与剩余伴奏的三帧历史。左右共用系数，门控由两者的相对能量确定。无需 PyTorch、CUDA 或原模型训练检查点。
