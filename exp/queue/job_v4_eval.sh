#!/bin/bash
# Fast GPU eval-only job (~5 min, ~0.15 units on T4) for v4 post-trained Alperen checkpoints.
source /content/repo/exp/queue/common.sh
pip -q install vocos soundfile pyarrow huggingface_hub faster-whisper librosa transformers 2>&1 | tail -1
mkdir -p /content/me_data "$O/eval"
tar -xf /content/me_raw.tar -C /content/me_data
ME_DIR="/content/me_data/me_raw"; [ -d "$ME_DIR" ] || ME_DIR="/content/me_data"

run ${HOURS:-2} bash -c '
  set -e
  cd /content/repo
  python -u exp/queue/eval_posttrain.py --out "'"$O"'/eval" --me_raw "'"$ME_DIR"'" \
    --ckpts "stage2_voice_lock=/content/stage2.pt" "stage3_short_sft=/content/stage3.pt" \
    --n_sent 99 --device cuda
'
finish $R
