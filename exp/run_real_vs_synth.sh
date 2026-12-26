#!/bin/bash
# Real (ISSAI) vs synthetic (Alania) pretraining data, small 'best' recipe, 6,000 steps each, scored on Freya.
#   best      = 71 h Alania (already scored, experiments/lab)
#   best_real = ~71 h ISSAI (first 100 shards)
#   best_mix  = ~35 h Alania + ~35 h ISSAI
# Validation bits use the Alania val set for all three (so they favour Alania); WER/UTMOS on Freya are the fair comparison.
D=/content/drive/MyDrive/yz50-demo-day
cd /content/repo && git pull -q < /dev/null; git log --oneline -1
pip -q install faster-whisper jiwer nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" 2>&1 | tail -1
mkdir -p /content/data/real /content/data/mix
ls $D/tokens/alania/train_*.npz | head -10 | while read f; do ln -sf $f /content/data/mix/a_$(basename $f); done
ls $D/tokens/real_issai/train_*.npz | head -100 | while read f; do ln -sf $f /content/data/real/train_r$(basename $f .npz | cut -c7-).npz; done
ls $D/tokens/real_issai/train_*.npz | head -50 | while read f; do ln -sf $f /content/data/mix/train_r$(basename $f .npz | cut -c7-).npz; done
for f in /content/data/mix/a_train_*.npz; do mv $f /content/data/mix/train_a$(basename $f .npz | cut -c9-).npz; done
ln -sf $D/tokens/alania/val.npz /content/data/real/val.npz; ln -sf $D/tokens/alania/val.npz /content/data/mix/val.npz
ls /content/data/real | wc -l; ls /content/data/mix | wc -l
for v in real mix; do
  python exp/lab.py --variant best_$v --data /content/data/$v --out $D/experiments/lab 2>&1 \
    | grep --line-buffered -E 'params|step": 6000|score|cfg [0-9]|resumed|Error|Traceback'
done
