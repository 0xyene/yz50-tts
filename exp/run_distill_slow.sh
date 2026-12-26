#!/bin/bash
# The remaining cloned sentences, slowed to Alperen's speaking pace, on a browser Colab GPU with Drive mounted.
#   setsid nohup bash /content/repo/exp/run_distill_slow.sh > <log> 2>&1 < /dev/null &
# Writes straight to Drive tokens/me_distill_slow, saving every 100 clips; running it again continues.
D=/content/drive/MyDrive/yz50-demo-day
cd /content/repo && git pull -q < /dev/null; git log --oneline -1
pip -q install voxcpm faster-whisper audiotsm 2>&1 | tail -1
export LD_LIBRARY_PATH=$(python -c "import nvidia.cublas.lib as a, nvidia.cudnn.lib as b; print(a.__path__[0] + ':' + b.__path__[0])"):$LD_LIBRARY_PATH
python -u -m pipeline.distill --me $D/tokens/me_read --n 8000 --text_shards 101 107 --speed 0.87 \
  --after $D/tokens/me_distill --out $D/tokens/me_distill_slow
