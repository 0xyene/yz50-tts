#!/bin/bash
# Get a fresh Colab VM ready for the lab: tokens, Alperen's raw recordings, the repo at HEAD, scoring packages.
#   exp/setup_vm.sh SESSION BUNDLE_DIR
# BUNDLE_DIR holds alania.tar (tokens/alania + tokens/me_read) and me_raw.tar (my_read wavs + sentences.json).
set -e
S=$1; B=$2; C=${COLAB:-$HOME/.local/bin/colab}; H=$(cd "$(dirname "$0")/.." && pwd)
git -C "$H" archive --format=tar -o "$B/repo.tar" HEAD
for f in alania me_raw repo; do "$H/exp/colab_put.sh" "$S" "$B/$f.tar" "/content/$f.tar"; done
printf '%s\n' '%%bash' 'cd /content && mkdir -p data repo && tar xf alania.tar -C data && tar xf me_raw.tar && tar xf repo.tar -C repo' \
  'pip -q install faster-whisper jiwer nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" 2>&1 | tail -1' \
  'ls data/alania | wc -l; ls me_raw | wc -l; nvidia-smi --query-gpu=name --format=csv,noheader' | $C exec -s "$S" --timeout 900 2>&1 | tail -4
