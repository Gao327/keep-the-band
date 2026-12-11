#!/bin/bash
cd "$(dirname "$0")" || exit 1
./RefineProbe --benchmark
status=$?
echo
if [[ -t 0 ]]; then read -r -p '按回车键关闭窗口 / Return to close '; fi
exit "$status"
