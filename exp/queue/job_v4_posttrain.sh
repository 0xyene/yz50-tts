#!/bin/bash
# Headless Colab GPU job: Wave 4 — v4 3-Stage Naturalness & Alperen Voice-Lock Post-Training + Eval.
# Inputs uploaded by run_job.sh:
#   /content/base.pt          (ar_vae2_fixed_mix.pt)
#   /content/v4_data_121h.tar (synth/ + real/ 121h AudioVAE2 shards)
#   /content/v4_voice_out.tar (me_real_audiovae2/ + me_distill_v2/audiovae2/ + me_short_mms/audiovae2/)
#   /content/me_raw.tar       (real Alperen wavs for 11-band timbre_z reference)
source /content/repo/exp/queue/common.sh
pip -q install vocos soundfile pyarrow huggingface_hub faster-whisper librosa 2>&1 | tail -1
mkdir -p /content/v4_data /content/v4_voice /content/me_data "$O/posttrain"
tar -xf /content/v4_data_121h.tar -C /content/v4_data
tar -xf /content/v4_voice_out.tar -C /content/v4_voice
tar -xf /content/me_raw.tar -C /content/me_data
ME_DIR="/content/me_data/me_raw"; [ -d "$ME_DIR" ] || ME_DIR="/content/me_data"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run ${HOURS:-6} bash -c '
  set -e
  cd /content/repo
  OUT="'"$O"'/posttrain"
  ME_DIR="'"$ME_DIR"'"
  BASE="/content/base.pt"

  # Locate Alperen AudioVAE2 shard dirs
  ME_REAL="/content/v4_voice/me_real_audiovae2"
  ME_DISTILL="/content/v4_voice/me_distill_v2/audiovae2"
  ME_SHORT="/content/v4_voice/me_short_mms/audiovae2"
  ls -lh "$ME_REAL" "$ME_DISTILL" "$ME_SHORT" 2>/dev/null || true

  # Build target lists dynamically (skip empty dirs cleanly)
  VOICE_TARGETS=()
  [ -n "$(ls "$ME_REAL"/*.npz 2>/dev/null)" ] && VOICE_TARGETS+=("$ME_REAL")
  [ -n "$(ls "$ME_DISTILL"/*.npz 2>/dev/null)" ] && VOICE_TARGETS+=("$ME_DISTILL")
  [ ${#VOICE_TARGETS[@]} -gt 0 ] || { echo "ERROR: no Alperen AudioVAE2 shards found"; exit 1; }

  echo "=== [1/4] Stage 1: Clean Expressive Anneal (real+expressive 65.8h, 1000 steps) ==="
  S1="$OUT/ar_vae2_stage1_anneal.pt"
  if [ ! -f "$S1" ]; then
    python -u exp/posttrain_v4.py --stage anneal --ckpt "$BASE" \
      --out "$OUT" --run ar_vae2_stage1_anneal \
      --target_data /content/v4_data/real \
      --steps 1000 --batch_size 8 --lr 8e-5 --schedule cosine \
      --eval_every 200 --save_every 500 --resume
  fi

  echo "=== [2/4] Stage 2: Consistency Alperen Voice-Lock (rank-32 LoRA + 45% replay + vel MSE 0.5) ==="
  S2="$OUT/ar_vae2_stage2_voice_lock.pt"
  if [ ! -f "$S2" ]; then
    python -u exp/posttrain_v4.py --stage voice_lock --ckpt "$S1" \
      --out "$OUT" --run ar_vae2_stage2_voice_lock \
      --target_data "${VOICE_TARGETS[@]}" \
      --replay_data /content/v4_data/synth /content/v4_data/real \
      --speaker 6 --lora --lora_r 32 --replay_frac 0.45 --w_vel 0.5 \
      --steps 1000 --batch_size 8 --lr 1e-4 --schedule cosine \
      --eval_every 200 --save_every 500 --patience 3 --resume
  fi

  echo "=== [3/4] Stage 3: MMS Short-Utterance SFT (1-3 words + 50% replay + vel MSE 0.25) ==="
  S3="$OUT/ar_vae2_stage3_short_sft.pt"
  if [ -n "$(ls "$ME_SHORT"/*.npz 2>/dev/null)" ]; then
    if [ ! -f "$S3" ]; then
      python -u exp/posttrain_v4.py --stage short_sft --ckpt "$S2" \
        --out "$OUT" --run ar_vae2_stage3_short_sft \
        --target_data "$ME_SHORT" \
        --replay_data "${VOICE_TARGETS[@]}" /content/v4_data/synth \
        --speaker 6 --replay_frac 0.50 --w_vel 0.25 \
        --steps 500 --batch_size 8 --lr 5e-5 --schedule cosine \
        --eval_every 100 --save_every 250 --patience 3 --resume
    fi
    FINAL_CKPT="$S3"
  else
    echo "No MMS short shards found — using Stage 2 as final checkpoint"
    FINAL_CKPT="$S2"
  fi

  echo "=== [4/4] Eval Stage 2 & Final Alperen checkpoints on pick (99) + 11-band timbre_z + demo WAVs ==="
  python -u exp/queue/eval_posttrain.py --out "$OUT" --me_raw "$ME_DIR" \
    --ckpts "stage2_voice_lock=$S2" "final_alperen_v4=$FINAL_CKPT" --n_sent 99 --device cuda
'
finish $R
