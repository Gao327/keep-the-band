#!/bin/bash
# Build an Apple Silicon app containing the separator and its inference runtime.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
    ""|--embedded) ;;
    *) echo 'Usage: native/build.sh [--embedded]' >&2; exit 2 ;;
esac
name=AccompanimentTap
build=build
app="$build/$name.app"
package=( ../.venv/lib/python*/site-packages/onnxruntime )
if [[ "${#package[@]}" != 1 || ! -f "${package[0]}/LICENSE" ]]; then
    echo 'Expected the project-local macOS onnxruntime wheel in .venv.' >&2
    exit 1
fi
runtime=( "${package[0]}"/capi/libonnxruntime.*.*.*.dylib )
if [[ "${#runtime[@]}" != 1 || ! -f "${runtime[0]}" ]]; then
    echo 'The project-local wheel needs to contain a versioned ONNX Runtime dylib.' >&2
    exit 1
fi
mkdir -p "$build"
stage=$(mktemp -d "$build/.stage.XXXXXX")
trap 'rm -rf "$stage"' EXIT
contents="$stage/$name.app/Contents"
mkdir -p "$contents/MacOS" "$contents/Frameworks" "$contents/Resources/licenses"
cp Info.plist "$contents/Info.plist"
plutil -lint "$contents/Info.plist" >&2
for locale in en zh-Hans; do
    localization="$locale.lproj"
    mkdir -p "$contents/Resources/$localization"
    for table in InfoPlist UI Errors; do
        plutil -lint "$localization/$table.strings" >&2
        cp "$localization/$table.strings" "$contents/Resources/$localization/"
    done
done
dylib="$contents/Frameworks/libonnxruntime.1.dylib"
cp "${runtime[0]}" "$dylib"
cp ../models/vocals.onnx "$contents/Resources/vocals.onnx"
digest=$(shasum -a 256 "$contents/Resources/vocals.onnx" | cut -d ' ' -f 1)
if [[ "$digest" != "f29a3d8fa596ce4672dd4dc77ccf224f2538389940264aad46ab8168311c2148" ]]; then
    echo 'The model SHA-256 differs from the published independent vocals partition.' >&2
    exit 1
fi
cp licenses/* "$contents/Resources/licenses/"
cp ../LICENSE "$contents/Resources/licenses/PROJECT-LICENSE"
cp "${package[0]}/LICENSE" "$contents/Resources/licenses/ONNXRUNTIME-LICENSE"
cp "${package[0]}/ThirdPartyNotices.txt" "$contents/Resources/licenses/ONNXRUNTIME-ThirdPartyNotices.txt"
codesign --force --sign - --timestamp=none "$dylib" >&2
target=arm64-apple-macosx14.2
xcrun clang -O2 -target "$target" -Iembedded -c embedded/VocalEngine.c -o "$stage/VocalEngine.o"
xcrun clang -O2 -target "$target" -Iembedded -c embedded/AdaptiveVocal.c -o "$stage/AdaptiveVocal.o"
xcrun clang++ -std=c++17 -O2 -target "$target" -c refine/RefineDSP.cpp -o "$stage/RefineDSP.o"
xcrun clang++ -std=c++17 -O2 -target "$target" -Ivendor/signalsmith \
    -c embedded/PitchEngine.cpp -o "$stage/PitchEngine.o"
xcrun swiftc -O -swift-version 5 -module-name "$name" -target "$target" \
    -module-cache-path "$build/ModuleCache" -file-prefix-map "$PWD=." \
    -framework AppKit -framework CoreAudio -framework AudioToolbox -framework AVFoundation -framework Accelerate \
    -I embedded main.swift Localization.swift TapCapture.swift TapPlayback.swift PitchCheck.swift AdaptiveCheck.swift RestorationCheck.swift \
    embedded/EmbeddedWorker.swift embedded/RestoredOutput.swift "$stage/VocalEngine.o" "$stage/AdaptiveVocal.o" \
    "$stage/PitchEngine.o" "$stage/RefineDSP.o" -lc++ "$dylib" \
    -Xlinker -rpath -Xlinker '@executable_path/../Frameworks' \
    -o "$contents/MacOS/$name"
codesign --force --sign - --timestamp=none --identifier org.accompanimentlab.tap "$stage/$name.app" >&2
codesign --verify --deep --strict "$stage/$name.app"
# Keep the previous working bundle while compiling and verifying its replacement.
if [[ -d "$app" ]]; then
    mv "$app" "$stage/previous.app"
    if ! mv "$stage/$name.app" "$app"; then
        mv "$stage/previous.app" "$app"
        exit 1
    fi
else
    mv "$stage/$name.app" "$app"
fi
echo "$PWD/$app"
