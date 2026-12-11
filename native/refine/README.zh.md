# Apple Silicon 本地伴奏修复测试

[English](README.en.md) · 简体中文

解压后双击 `Test-on-this-Mac.command`。程序在 CPU 上生成双声道测试信号，运行完整的人声分离及修复，不用安装音频驱动、Python 或下载模型。最低系统为 macOS 14.2，架构为 arm64。macOS 若拦截本地签名的可执行程序，请先核实文件来源，可在系统设置的「隐私与安全性」查看打开选项。

测试按每包 512 帧统计耗时，预算约 11.61 毫秒。RTF 越低，余量越大，1.0 表示计算恰好等于歌曲时长。五种模式分别测试 75% 和 100% 去人声。每组预热约 1 秒，再测 15 秒。full 包括分离模型、后处理及混音，post 包括分离后至混音的工作。p95、p99 分别表示 95%、99% 的包低于这一耗时。音频设备、捕获、播放器队列和听感需在实际播放中另测。

也可以在终端进入解压目录，渲染自己的 44.1 kHz 双声道 PCM WAV 文件：

```sh
./RefineProbe --render original 75 input.wav fixed.wav
./RefineProbe --render direct 75 input.wav direct.wav
./RefineProbe --render flow-zero 75 input.wav flow-zero.wav
./RefineProbe --render protected 75 input.wav protected.wav
```

第二个参数是去人声百分比，可设 0 至 100。original 使用原分离器，direct 是确定性回归，flow-zero 是 1.4 的四步生成式修复。1.5 界面的「生成式（乐器保护）」对应 protected。它在同一个生成模型后估计当前声段需要减去多少人声，判断为干净乐器时直接播放对齐后的原音。若要比较采样的影响，CLI 可选 flow，使用可复现的固定随机种子。相同强度、相同音量试听更容易比较。修复器有 24 个未来频谱帧，含叠加合成的流式波形延迟合计 12800 个采样（约 290 毫秒），在 128 个采样的原分离器延迟之外。文件渲染会补齐结尾、裁掉延迟并保留原始采样数。输出是 32 位浮点 WAV，保留电平，不覆盖同名文件。程序可以离线运行。

上游模型、派生权重、训练片段和运行库的归属与许可见 licenses。
