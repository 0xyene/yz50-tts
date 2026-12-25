#!/bin/bash
# Full-size pretrain on a browser Colab A100 with Drive mounted and HF_TOKEN in the environment.
#   !bash /content/repo/exp/run_big.sh
# Checkpoints, logs and scores go to Drive experiments/big; running it again resumes from the last checkpoint.
D=/content/drive/MyDrive/yz50-demo-day
cd /content/repo && git pull -q; git log --oneline -1
pip -q install faster-whisper jiwer nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" 2>&1 | tail -1
mkdir -p /content/data
[ -d /content/data/alania ] || cp -r $D/tokens/alania /content/data/
ls /content/data/alania | wc -l
python exp/lab.py --variant big --data /content/data/alania --out $D/experiments/big 2>&1 \
  | grep --line-buffered -E 'params|eval|score|cfg [0-9]|resumed|Error|Traceback|step [0-9]*000/'
