#!/bin/bash
# v3 again, now with all the clones (first 1,882 + the slowed ones). Writes to Drive experiments/voice3d.
D=/content/drive/MyDrive/yz50-demo-day
cd /content/repo && git pull -q < /dev/null; git log --oneline -1
pip -q install faster-whisper jiwer nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" 2>&1 | tail -1
mkdir -p /content/data
[ -d /content/data/alania ] || cp -r $D/tokens/alania /content/data/
python -u exp/voice_lab.py --pre $D/experiments/big/big.pt --me_read $D/tokens/me_read \
  --distill $D/tokens/me_distill,$D/tokens/me_distill_slow --out $D/experiments/voice3d --no_clean \
  --steps_to_try 600 900 1500 --alphas 0.6 0.7 0.85 --cfgs 1.5 2.0 2>&1 | grep --line-buffered -vE 'it/s|%\|'
