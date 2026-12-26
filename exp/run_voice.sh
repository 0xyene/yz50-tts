#!/bin/bash
# Voice fine-tune on top of the full-size lab model, on a browser Colab GPU with Drive mounted.
#   !bash /content/repo/exp/run_voice.sh      (after /content/me_distill.tar is uploaded, the first time)
# Everything goes to Drive experiments/voice3c; running it again continues where it stopped.
D=/content/drive/MyDrive/yz50-demo-day
cd /content/repo && git pull -q; git log --oneline -1
pip -q install faster-whisper jiwer nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" 2>&1 | tail -1
mkdir -p $D/experiments/voice3c /content/data
if [ -f /content/me_distill.tar ] && [ ! -d $D/tokens/me_distill ]; then tar xf /content/me_distill.tar -C $D/tokens/; fi
ls $D/tokens/me_distill | grep -c npz
python exp/voice_lab.py --pre $D/experiments/big/big.pt --me_read $D/tokens/me_read --distill $D/tokens/me_distill \
  --out $D/experiments/voice3c 2>&1 | grep --line-buffered -vE 'it/s|%\|'
