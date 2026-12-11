# Keep the Band · 留伴

[English](README.en.md) · 简体中文

在 Apple Silicon Mac 上实时压低歌曲中的人声，让伴奏继续播放。打开你常用的浏览器或音乐播放器即可使用，只有最终混音也能处理。所有音频都在本机推理，使用发行版无需安装 Python 或虚拟音频驱动。

[下载 macOS App](https://github.com/Gao327/keep-the-band/releases/download/v1.5.1/AccompanimentTap-macOS.zip) · [v1.5.1 发布页](https://github.com/Gao327/keep-the-band/releases/tag/v1.5.1)

## 开始播放

App 默认跟随 macOS 的语言偏好。在窗口中的 **Language / 语言** 菜单可以选择 **跟随系统**、**English** 或 **简体中文**。播放时也能切换，下次打开会记住你的选择。

1. 在 **macOS 14.2 或以上的 Apple Silicon Mac** 上解压 `AccompanimentTap-macOS.zip`，打开 `AccompanimentTap.app`。
2. 在浏览器或播放器放一首歌，点击 **开始去人声**，按 macOS 提示允许录制系统音频。如果系统要求重开 App，授权后重新打开。权限也可在「系统设置 → 隐私与安全性 → 录屏与系统录音」查看。
3. 使用耳机或扬声器试听。点 **停止并恢复原声** 或关闭窗口，即可回到原来的声音。处理期间，其他应用播放的通知音也会进入混音。

初次打开时，去人声模式为「固定」，强度为 **75%**，输出修复关闭。播放中可以切换 **50% / 75% / 100%**，百分比控制从混音中减去多少*估计的人声*。鼓和吉他被削弱时可调低一档。如果想跟唱，可以按半音在 **−12 至 +12** 之间升降调，速度不变。

要试 1.5 的**乐器保护**，在开始前将「输出修复（实验）」设为「生成式（乐器保护）」。选一段先有间奏、再有主唱的音乐，固定音量、去声强度和调性，分别在修复开启及关闭时从同一处重播。开启修复会额外预读约 **0.30 秒**。

## 音频是怎样处理的

1. **采集系统播放声。** macOS Core Audio Tap 获取排除本程序的系统音频。音频整理成 44.1 kHz 立体声，每包 512 帧送入推理工作线程。
2. **估计人声。** StemgenRT 的独立人声 ONNX 模型以 128 帧为一步，保留上一步的网络状态。程序将原混音延迟 128 帧，与估计对齐，再按所选强度减去人声。「按片段」和「片段＋音色」还可依近期频谱和立体声特征调整估计。 [StemgenRT 上游](https://github.com/sweetspotsoundsystem/stemgen-rt) · [原生分离代码](native/embedded/VocalEngine.c)
3. **决定哪些乐器应保持原样。** 实验模式在 1,024 帧的短时傅里叶变换窗内分析 12 个频带。一个四步条件流模型估计每个频带应补回多少初始伴奏和人声信号。随后，1.5 的保护模型根据当前及前后各 24 帧的频谱特征，预测 0 到 1 的去声系数。系数为零时直接输出对齐后的原始立体声，为一时减去完整的修正人声估计，中间值平滑过渡。训练时同时给模型听有原唱的混音和仅含乐器的分轨，后者的目标是保留原音。 [修复实验](RESTORATION.md) · [乐器保护训练与实现](IDENTITY.md)
4. **移调与播放。** 原调直接输出上述结果。有升降调时，用 Signalsmith Stretch 同时处理左右声道，再送往当前音频设备。移调时需额外缓冲约 70 毫秒。 [移调实现](native/embedded/PitchEngine.cpp)

## 1.5 的实际成绩

测试使用 SiSEC18-MUS 短片段发布包 `test/` 中全部 **50 首歌**，每首约 6.8 秒，共 340 秒。对每首歌分别输入含原唱混音和干净伴奏，后者由鼓、贝斯及其他乐器分轨相加而成。保护模型另外使用训练集的 32 首歌拟合、8 首歌校准。以前版本也在这 50 首测试曲目上报告过结果。 [数据集与下载](https://zenodo.org/records/3270814) · [逐曲结果](results/identity_paired.json)

以下均使用固定去声模式、**100% 强度、原调**。SDR 衡量输出波形与参考伴奏的差异，数值越高越接近参考。表中的 dB 增益先逐曲计算，再取中位数。

| 测试 | 比较对象 | 结果 |
| --- | --- | --- |
| 输入纯伴奏，比较乐器保真度 | 1.5 乐器保护与 1.4 生成式修复 | **+3.10 dB**，49 首改善、1 首持平。逐曲自举 95% 区间为 +1.62 至 +7.26 dB。 |
| 输入纯伴奏，比较乐器保真度 | 1.5 乐器保护与关闭输出修复 | **+0.29 dB**，32 首改善、18 首下降。 |
| 输入含原唱混音，比较伴奏保真度和原唱残留 | 1.5 乐器保护与 1.4 生成式修复 | 伴奏 SDR 中位变化约 **0.00 dB**。2 首的相干原唱残留增加超过 0.1 dB，最大增加 0.31 dB。 |
| 输入纯伴奏，比较波形是否逐采样一致 | 1.5 输出与原始伴奏 | 59.25% 的立体声采样帧直接通过；**1,464 / 3,400** 个完整的 100 毫秒窗口逐采样一致。0 / 50 首从头到尾完全一致。 |

在包含两秒原唱的 50 次转场测试中，49 次触发去声。其中 44 次在歌声结束后两秒内重新进入低处理强度，这 44 次的恢复时间中位数为 **715 毫秒**。另测中央声像的合成长笛、中音萨克斯和小号独奏，这些持续的主旋律仍容易被误当成人声而削弱。以上结果来自短片段的波形比较，听感尚未经过盲测。 [转场与局限](IDENTITY.md) · [独奏测试](results/identity_solos.json)

## M1 兼容目标与 M2 Max 实测

App 以基础款 M1 可执行的 arm64 指令集和 macOS 14.2 为构建目标。目前的实机计算测试来自 **M2 Max CPU**。100% 去声、开启乐器保护时，1,292 个 512 帧音频包的处理耗时 p99 为 **2.64 毫秒**，每包预算为 **11.61 毫秒**，此次测量没有超时包。该数值包括分离、修复与混音的计算时间；从播放器到扬声器的实际延迟还包括预读、系统采集和设备缓冲。 [原始测速日志](results/identity_native_m2_max.txt)

基础款 M1 的持续播放性能尚待真机验证。要在自己的 Mac 上测速，解压测速工具后双击 `Test-on-this-Mac.command`，查看 `protected` 一行的 p99 和超时包数。该工具也能以相同强度渲染自己的 WAV 做对照。 [下载测速工具](https://github.com/Gao327/keep-the-band/releases/download/v1.5.1/AccompanimentRefineProbe-macOS.zip) · [测速与渲染命令](native/refine/README.zh.md)

## 从源码构建与验证

在 Apple Silicon Mac 上安装 Xcode 命令行工具，准备原生 Python 3.12 或以上版本，然后在仓库根目录运行。首次获取 Python 依赖和上游人声模型需要联网，构建脚本会校验模型的 SHA-256。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python stem.py fetch models/vocals.onnx
./native/build.sh --embedded
open native/build/AccompanimentTap.app
```

验证分离、强度切换、移调、曲内自适应和乐器保护，可在同一虚拟环境运行：

```sh
python -m unittest discover -v
app=native/build/AccompanimentTap.app/Contents/MacOS/AccompanimentTap
"$app" --self-test
"$app" --pitch-self-test
"$app" --adaptive-self-test
"$app" --restoration-self-test
```

训练和逐曲评测需要 FFmpeg 及另行获取的分轨数据。 [1.5 训练和评测命令](IDENTITY.md) · [1.4 修复模型对照](RESTORATION.md) · [早期 Python 分离实验](RESEARCH.md) · [历次基准结果](RESULTS.md)

关于音乐分离的评测背景，可参阅 [SiSEC 2018](https://arxiv.org/abs/1804.06267)。DiCoSe 研究了在已有分离器之后用扩散与一致性蒸馏做修复；本仓库的实时实验使用小型条件流调整频带增益，成绩以本页的本地评测为准。[DiCoSe 论文](https://arxiv.org/abs/2412.06965)

## 许可

原创 Swift、C/C++ 和 Python 程序代码采用 **MIT**。上游 StemgenRT 人声模型和本项目发布的自适应、修复与乐器保护参数采用 **CC BY-NC-SA 4.0**；这包括 `.npz` 文件和编译进 C++ 头文件的权重常量。分发权重时须保留署名和许可、注明修改，改编权重须按相同条件分享。随包权重限非商业使用。仓库提供数据集的来源和逐曲署名，训练录音需从原发布方获取。 [代码许可](LICENSE) · [权重许可](native/licenses/CC-BY-NC-SA-4.0.txt) · [上游权重声明](native/licenses/WEIGHTS-LICENSE.md) · [贡献者与第三方组件](native/licenses/ATTRIBUTION.txt)
