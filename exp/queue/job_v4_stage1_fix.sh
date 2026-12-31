#!/bin/bash
# Headless Colab L4 job: v4 Stage-1 Audit Fix Verification (f5_mas_pure + ar_vae2_fixed).
# Apples-to-apples 355h budget against prior Stage-1 runs:
#   f5_mas_pure:   4000 steps x 320 s (no premature --shortcut, 16 Euler steps) -> tests UTMOS lift from 2.50
#   ar_vae2_fixed: 5333 steps x 240 s (--stop_pos_weight 5.0, no premature --shortcut, 16 steps) -> fixes 10.4% WER / 26.3 cps
# Est. L4 time: ~2.0-2.5 h (~5.5-6.8 units). Results + checkpoints saved to $O/v4_stage1.
source /content/repo/exp/queue/common.sh
pip -q install vocos soundfile pyarrow datasets huggingface_hub 2>&1 | tail -1
export DRIVE_DIR="$O"
export OUT="$O/v4_stage1"
export CACHE="/content/cache_v4"
mkdir -p "$OUT" "$CACHE"

run ${HOURS:-5} bash -c '
  set -e
  echo "=== [1/2] f5_mas_pure (4000 x 320s) ==="
  STEPS=4000 BATCH_SECONDS=320 bash /content/repo/exp/run_v4_stage1.sh f5_mas_pure
  echo "=== [2/2] ar_vae2_fixed (5333 x 240s) ==="
  STEPS=5333 BATCH_SECONDS=240 bash /content/repo/exp/run_v4_stage1.sh ar_vae2_fixed
'
finish $R
