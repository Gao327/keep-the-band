#!/bin/zsh
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
folder="${0:A:h}"
if [[ ! -f "$folder/accompany.py" ]]; then
  print -u2 "请从完整的源码目录运行启动器，目录中应含 accompany.py。"
  exit 1
fi
cd "$folder"
py="$folder/.venv/bin/python"
model="$folder/models/vocals.onnx"
mode="${1:-}"
if [[ -z "$mode" ]]; then
  print '1  选择本地歌曲，边去人声边播放'
  print '2  打开免驱动的实时伴奏窗口'
  read 'selection?输入 1 或 2，再按回车 [1]：'
  case "${selection:-1}" in
    1) mode=--file ;;
    2) mode=--live ;;
    *) print -u2 '请输入 1 或 2。'; exit 2 ;;
  esac
fi
case "$mode" in
  --file)
    if [[ ! -x "$py" || ! -f "$model" ]]; then
      print -u2 '找不到本项目的运行环境或模型，请按项目 README 的安装步骤准备后再打开。'
      exit 1
    fi
    source_file="${2:-}"
    if [[ -z "$source_file" ]]; then
      source_file=$(/usr/bin/osascript -e 'POSIX path of (choose file with prompt "选择要实时去人声的歌曲或视频")') || exit 0
    fi
    [[ -f "$source_file" ]] || { print -u2 '未找到音频文件。'; exit 1; }
    print "正在播放伴奏：${source_file:t}。按 Ctrl-C 停止。"
    ffmpeg -nostdin -hide_banner -loglevel error -i "$source_file" -map 0:a:0 -ac 2 -ar 44100 -f f32le pipe:1 |
    "$py" -c '
import sys
import numpy as np
from pipeline import HOP, Separator
s = Separator(sys.argv[1])
pending = 0
skip = s.delay_samples
block_bytes = HOP * 8 * 8
def emit(x):
    global skip, pending
    y = s.playback(x)
    cut = min(skip, len(y))
    skip -= cut
    valid = y[cut:cut + pending]
    sys.stdout.buffer.write(valid.astype("<f4", copy=False).tobytes())
    pending -= len(valid)
try:
    while raw := sys.stdin.buffer.read(block_bytes):
        x = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
        pending += len(x)
        if len(x) % HOP:
            x = np.pad(x, ((0, HOP - len(x) % HOP), (0, 0)))
        emit(x)
    while pending:
        emit(np.zeros((HOP, 2), np.float32))
    sys.stdout.buffer.flush()
except (KeyboardInterrupt, BrokenPipeError):
    pass
' "$model" |
    ffplay -hide_banner -loglevel error -nostats -nodisp -autoexit -f f32le -sample_rate 44100 -ch_layout stereo -i pipe:0
    ;;
  --live)
    app="$folder/native/build/AccompanimentTap.app"
    if [[ ! -x "$app/Contents/MacOS/AccompanimentTap" ]]; then
      print -u2 '请双击已解压的 AccompanimentTap.app。源码构建说明位于 README。'
      exit 1
    fi
    exec /usr/bin/open "$app"
    ;;
  *) print -u2 '用法：try-accompaniment.command [--file 歌曲路径 | --live]'; exit 2 ;;
esac
