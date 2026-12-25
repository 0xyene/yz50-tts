#!/bin/bash
# Run the lab on a Colab GPU opened in the browser, with Drive mounted at /content/drive. Results, logs, sample audio and
# resume checkpoints go straight to Drive, so a lost browser or VM loses at most the run since its last eval.
#   (in a notebook cell, after drive.mount)  !bash /content/repo/exp/colab_lab.sh base modern ...
set -e
D=/content/drive/MyDrive/yz50-demo-day
OUT=$D/experiments/lab
pip -q install faster-whisper jiwer nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" 2>&1 | tail -1
mkdir -p /content/data "$OUT"
[ -d /content/data/alania ] || cp -r "$D/tokens/alania" /content/data/
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /content/repo
python exp/lab.py --variant "$@" --data /content/data/alania --out "$OUT" 2>&1 \
  | grep --line-buffered -E 'params|eval|score|cfg |resumed|Error|Traceback|step [0-9]*000/'
