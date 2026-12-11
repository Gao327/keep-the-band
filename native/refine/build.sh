#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=../build
mkdir -p "$base"
stage=$(mktemp -d "$base/.refine.XXXXXX")
trap 'rm -rf "$stage"' EXIT
pkg=AccompanimentRefineProbe
out="$stage/$pkg"
mkdir -p "$out/licenses"
ort=( ../../.venv/lib/python*/site-packages/onnxruntime )
dylib=( "${ort[0]}"/capi/libonnxruntime.*.*.*.dylib )
cp "${dylib[0]}" "$out/libonnxruntime.1.dylib"
cp ../../models/vocals.onnx "$out/vocals.onnx"
digest=$(shasum -a 256 "$out/vocals.onnx" | cut -d ' ' -f 1)
[[ "$digest" == f29a3d8fa596ce4672dd4dc77ccf224f2538389940264aad46ab8168311c2148 ]]
cp ../licenses/* "$out/licenses/"
cp ../../LICENSE "$out/licenses/PROJECT-LICENSE"
cp "${ort[0]}/LICENSE" "$out/licenses/ONNXRUNTIME-LICENSE"
cp "${ort[0]}/ThirdPartyNotices.txt" "$out/licenses/ONNXRUNTIME-ThirdPartyNotices.txt"
cp Test-on-this-Mac.command README.zh.md README.en.md "$out/"
target=arm64-apple-macosx14.2
for source in VocalEngine AdaptiveVocal; do
    xcrun clang -O2 -target "$target" -I../embedded -c "../embedded/$source.c" -o "$stage/$source.o"
done
xcrun clang++ -O2 -std=c++17 -target "$target" -I../embedded RefineDSP.cpp Probe.cpp \
    "$stage/VocalEngine.o" "$stage/AdaptiveVocal.o" "$out/libonnxruntime.1.dylib" \
    -Xlinker -rpath -Xlinker '@executable_path' -framework Accelerate -framework AudioToolbox \
    -framework CoreFoundation -o "$out/RefineProbe"
for bin in libonnxruntime.1.dylib RefineProbe; do
    codesign --force --sign - --timestamp=none "$out/$bin"
    codesign --verify --strict "$out/$bin"
done
if [[ -d "$base/$pkg" ]]; then mv "$base/$pkg" "$stage/prev"; fi
if ! mv "$out" "$base/$pkg"; then
    if [[ -d "$stage/prev" ]]; then mv "$stage/prev" "$base/$pkg"; fi
    exit 1
fi
echo "$PWD/$base/$pkg"
