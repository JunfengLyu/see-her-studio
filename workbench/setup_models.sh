#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
mkdir -p models/weights/openvoice-v2

if [ ! -d models/OpenVoice/.git ]; then
    git clone https://github.com/myshell-ai/OpenVoice.git models/OpenVoice
    git -C models/OpenVoice checkout --detach 74a1d147b17a8c3092dd5430504bd83ef6c7eb23
fi

sherpa_releases=https://github.com/k2-fsa/sherpa-onnx/releases/download
openvoice_converter=https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/main/converter
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT HUP INT TERM
cd models/weights

download() {
    if [ ! -s "$2" ]; then
        curl -fLsS --retry 2 "$1" -o "$2.part"
        mv "$2.part" "$2"
    fi
}

unpack() {
    if [ ! -s "$3" ]; then
        curl -fLsS --retry 2 "$sherpa_releases/$1/$2.tar.bz2" -o "$temporary/model.tar.bz2"
        tar xjf "$temporary/model.tar.bz2"
    fi
}

sensevoice=sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17
segmentation=sherpa-onnx-pyannote-segmentation-3-0
spleeter=sherpa-onnx-spleeter-2stems-fp16
unpack asr-models "$sensevoice" "$sensevoice/model.int8.onnx"
unpack speaker-segmentation-models "$segmentation" "$segmentation/model.onnx"
unpack source-separation-models "$spleeter" "$spleeter/vocals.fp16.onnx"
download "$sherpa_releases/asr-models/silero_vad.onnx" silero_vad.onnx
download "$sherpa_releases/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx" campplus.onnx
download "$openvoice_converter/config.json" openvoice-v2/config.json
download "$openvoice_converter/checkpoint.pth" openvoice-v2/checkpoint.pth
