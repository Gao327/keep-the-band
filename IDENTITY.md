# 伴奏 1.5 · 乐器保护

[English](IDENTITY.en.md) · 简体中文

在 macOS 14.2 或更高版本的 Apple Silicon Mac 上解压 App。开始去人声前，在「输出修复（实验）」一行选择「生成式（乐器保护）」。第一次使用按系统提示允许录制系统音频。比较时设为「固定」、100%、原调，在相同音量下重复听同一段前奏和第一句歌声。选「关闭」可回到原来的低延迟分离器，修复选项在停止后切换。

## 原样播放是怎样实现的

分离器先估计人声，1.4 的生成式模型用四步条件流修正这份估计。1.5 在此基础上学习一个 0 到 1 的系数，控制最后要从混音里减去多少估计人声。当系数为零时，1.5 将对齐后的原始左右声道样本直接送到输出。当系数为一时，使用 1.4 的完整修正结果。系数在两个频谱帧之间平滑过渡。开启升降调时，后续移调仍会改变播放波形。

模型用 12 个频带分析估计人声与伴奏的能量、相关性及立体声分布，合并当前帧和前后各 24 帧的信息，得到 60 个输入。训练时，为同一首歌准备两个例子：一次输入有原唱的完整混音，一次只输入其乐器分轨。两次都从头运行分离器。纯乐器的训练目标是原声，有原唱时则根据真实人声和分离误差决定应减去多少。部署时只需播放器的立体声。权重文件为 998 字节，沿用原先约 0.30 秒前瞻（12,800 个采样的波形对齐偏移，约 290 毫秒）。

40 首许可训练录音按艺人划分，32 首拟合新模型，另 8 首选择运行阈值。1.4 的冻结修复器在此前的训练中使用过这 40 首。50 首评测曲目从未用于本次拟合或阈值选择，以前版本已在同一批曲目上报告过结果。两次拟合得到相同的权重文件。训练记录含逐曲划分、目标和阈值选择过程。[训练记录](results/identity_training.json) · [训练数据署名](native/licenses/ATTRIBUTION.txt)

## 与上版相比，什么时候有效

用 50 首歌各约 6.8 秒的分轨片段，分别送入有原唱的混音、只含乐器的伴奏。在 100% 去声和原调下比较，同一曲目的每个处理模式接收同一份输入和分离估计。下表的 dB 差值按曲目配对后取中位数。波形 SDR 越高，与真实伴奏的误差越小。

| 对照 | 曲目数 | 结果 |
| --- | ---: | --- |
| 纯伴奏，比较 1.5 与 1.4 生成式 | 50 | SDR +3.10 dB，49 段提高，1 段持平。曲目自举 95% 区间为 +1.62 至 +7.26 dB。 |
| 纯伴奏，比较 1.5 与完全关闭输出修复 | 50 | SDR +0.29 dB，32 段提高，18 段下降。 |
| 含原唱混音，比较 1.5 与 1.4 生成式 | 50 | 伴奏 SDR 差异的中位数约为 0 dB。2 段的相干原唱残留多出 0.1 dB 以上，最大增加 0.31 dB。 |
| 纯伴奏对比原始乐器，统计实际完全相同的样本 | 50 | 把所有曲目合在一起，59.25% 的采样帧触发完全直通，43.06% 的完整 100 毫秒窗逐采样等于原声。没有整段完全相同的录音。 |

单看纯伴奏，向原声混回得越多，波形误差自然越小。因此还测了人声什么时候能重新被压住、歌声停后要等多久才恢复保护。在 50 条连续的「纯伴奏 → 两秒原唱 → 纯伴奏」测试中，49 条检测到原唱。在这 49 条中，有 44 条在歌声结束后两秒内将处理强度降至 10% 或以下并维持至少 20 毫秒，达标者用时中位数为 715 毫秒。这个时间描述判定恢复速度，固定音频链延迟另计。以上指标没有经过盲听评分。[逐曲数据与定义](results/identity_paired.json)

另外用同一条旋律演奏七种中央声像的单音乐器，检验有颤音、持续音时的误判。钢琴与尼龙弦吉他的采样帧分别约 90% 和 95% 受到完全保护。长笛、中音萨克斯和小号的直接通过比例接近零，独奏主旋律仍可能被严重削弱。这些是本地音色库合成的压力测试，结果不能代表所有真实乐器录音。[各音色结果](results/identity_solos.json)

## 试听与基础款 M1

`vocal-identity-preview.flac` 对同一段录音使用相同增益和 100% 去声，每段内只有第 2 至 4.5 秒带原唱。两个示例中，一个几乎没有改变，另一个在开头短暂触发保护。录音来源和 CC BY-NC-SA 3.0 署名随音频保存。

| 曲目 | 混音输入 | 关闭修复 | 1.4 生成式 | 1.5 乐器保护 |
| --- | ---: | ---: | ---: | ---: |
| The Easton Ellises · Falcon 69 | 0 秒 | 7 秒 | 14 秒 | 21 秒 |
| The Easton Ellises · SDRNR (Baumi) | 28 秒 | 35 秒 | 42 秒 | 49 秒 |

App 和测速工具均以 arm64、macOS 14.2 为构建目标，训练及原生运行验证在 M2 Max 进行。100% 去声时，分离、修复与混音的 p99 为 2.64 毫秒，每包预算 11.61 毫秒，1,292 包内无超时。没有基础款 M1 真机播放数据。解压 `AccompanimentRefineProbe-macOS.zip` 后双击 `Test-on-this-Mac.command` 即可在目标机器重测，查看 `protected` 一行。实际系统音频采集、声音设备和蓝牙缓冲还会增加延迟。[实测日志](results/identity_native_m2_max.txt) · [原生与 Python 数值对照](results/identity_native_parity.json)

## 复现

按 [本地环境与模型获取说明](README.md) 安装依赖，取得 `models/vocals.onnx`，再将 SiSEC18-MUS 的 `MUSDB18-7-STEMS.zip` 放在下载目录。下列命令从相同的训练曲目重做保护模型，再用新训练的权重进行评测。1.4 的冻结修复权重已包含在源码包中。

```sh
python prepare_musdb7.py --zip ~/Downloads/MUSDB18-7-STEMS.zip \
  --train-list native/licenses/Adaptive-training-tracks.txt --out data7-cc
mkdir -p run-identity
python identity_guard.py --train data7-cc/train.json --cache run-identity/train-cache \
  --weights run-identity/guard.npz --report run-identity/train.json
python evaluate_identity.py --manifest data7-cc/test.json --guard run-identity/guard.npz \
  --training-report run-identity/train.json --out run-identity/paired.json
```

单乐器测试使用 macOS 自带的 DLS 音色库。源包只含重放和评分代码，不含该音色库或从中生成的录音。要以已发布的权重复现，在项目目录运行 `python evaluate_identity_solos.py`。自训权重集成时，在开发副本中以新文件替换 `models/identity-guard.npz`，运行 `python native/refine/export_weights.py`，然后运行 `native/build.sh --embedded` 与 `native/refine/build.sh`。独立工具的 `--render protected 100 input.wav output.wav` 可渲染 1.5，`flow-zero` 可复现 1.4。
