#!/bin/bash
# Headless Colab GPU job: v4 Stage-1 Audit Fix + 60/40 Real/Expressive Mix (ZERO re-encoding!).
# Input uploaded by run_job.sh: /content/v4_data_121h.tar (synth/ 55.15h + real/ 65.86h = 121.01h AudioVAE2 shards)
# Runs:
#   1. f5_mas_pure_mix:   4000 x 320s (355h), AudioVAE2 + MAS, 60/40 mix, pure FM (no premature --shortcut, 16 steps)
#   2. ar_vae2_fixed_mix: 5333 x 240s (355h), AudioVAE2 + stop_pos_weight=5.0, 60/40 mix, pure FM (no premature --shortcut, 16 steps)
source /content/repo/exp/queue/common.sh
pip -q install vocos soundfile pyarrow huggingface_hub 2>&1 | tail -1
mkdir -p /content/v4_data "$O/v4_stage1"
tar -xf /content/v4_data_121h.tar -C /content/v4_data
ls -lh /content/v4_data/synth /content/v4_data/real | head -25
OUT="$O/v4_stage1"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run ${HOURS:-6} bash -c '
  set -e
  cd /content/repo
  OUT="'"$OUT"'"
  COMMON="--feat audiovae2 --shard_dir /content/v4_data/synth --issai_dir /content/v4_data/real --real_frac 0.40 --preset small --opt normuon --split pick --score 99 --samples --out $OUT"

  if [ -f "$OUT/f5_mas_pure_mix.pt" ]; then
    echo "=== [1/2] f5_mas_pure_mix already done — skipping ==="
  else
    echo "=== [1/2] f5_mas_pure_mix (4000 x 320s, 60/40 mix, pure FM 16 steps) ==="
    python -u exp/lab_v4_codec.py --run f5_mas_pure_mix --model f5_flow $COMMON \
      --eval_every 500 --eval_wer_every 1000 --save_every 1000 \
      --steps 4000 --batch_seconds 320 --use_mas --n_steps 16 --canon --ctc_weight 0.05
  fi

  if [ -f "$OUT/ar_vae2_fixed_mix.pt" ]; then
    echo "=== [2/2] ar_vae2_fixed_mix already done — skipping ==="
  else
    echo "=== [2/2] ar_vae2_fixed_mix (8000 x 160s = 355h, 60/40 mix, separate_real_speakers, stop_pos_weight=5.0, pure FM 16 steps) ==="
    python -u exp/lab_v4_codec.py --run ar_vae2_fixed_mix --model ar_flow $COMMON \
      --eval_every 1000 --eval_wer_every 2000 --save_every 2000 \
      --steps 8000 --batch_seconds 160 --input_noise 0.05 --patch 2 --ctc_upsample 2 \
      --stop_pos_weight 5.0 --separate_real_speakers --canon --mhc_lanes 4 \
      --backbone_text_drop 0.1 --cond_drop 0.0 --flow_repeats 4 --ctc_weight 0.1 --n_steps 16
  fi

  python -c "import json, sys; sys.path.insert(0, \"exp\"); import lab_v4_codec; print(lab_v4_codec.results_table(json.load(open(\"$OUT/results_v4.json\"))))" | tee "$OUT/stage1_table.md"
'
finish $R
