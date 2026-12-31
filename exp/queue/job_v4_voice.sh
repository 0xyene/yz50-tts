#!/bin/bash
# Headless Colab L4 job: Alperen Voice Upgrade (VoxCPM2 rank-32 LoRA + Distillation v2 + MMS short utterances).
# Input uploaded by run_job.sh: /content/in/me_raw.tar
# Outputs in $O: alperen_lora/, me_distill_v2/ (48kHz WAV + AudioVAE2 .npz), me_short_mms/ (AudioVAE2 .npz).
# Est. L4 time: ~2-3 h (~5.5-8 units).
source /content/repo/exp/queue/common.sh
pip -q install voxcpm soundfile pandas pyarrow datasets huggingface_hub transformers torchaudio 2>&1 | tail -1
mkdir -p /content/me_data "$O/alperen_lora" "$O/me_distill_v2" "$O/me_short_mms"
ME_TAR=/content/me_raw.tar; [ -f "$ME_TAR" ] || ME_TAR=/content/in/me_raw.tar
tar -xf "$ME_TAR" -C /content/me_data
ME_DIR="/content/me_data/me_raw"
[ -d "$ME_DIR" ] || ME_DIR="/content/me_data"

run ${HOURS:-5} bash -c '
  set -e
  cd /content/repo
  O="'"$O"'"; ME_DIR="'"$ME_DIR"'"
  echo "=== [1/3] Download VoxCPM2 + Prep & Train Rank-32 LoRA on Alperen recordings ==="
  VOX_DIR=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download(\"openbmb/VoxCPM2\"))")
  echo "VoxCPM2 path: $VOX_DIR"
  python -u -m pipeline.distill_v2 --me "$ME_DIR" --out "$O/alperen_lora" --out_sr 48000 --prep_lora "$VOX_DIR"
  # Keep exact effective batch size (16) while cutting peak VRAM in half on 16GB T4 GPUs
  VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d " ")
  if [ "${VRAM_MB:-0}" -lt 20000 ]; then
    sed -i "s/^batch_size: 2/batch_size: 1/; s/^grad_accum_steps: 8/grad_accum_steps: 16/; s/^max_batch_tokens: 8192/max_batch_tokens: 4096/" "$O/alperen_lora/lora.yaml"
    echo "[T4 16GB] tuned lora.yaml -> batch_size=1, grad_accum_steps=16, max_batch_tokens=4096"
  fi
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  if [ ! -d "$O/alperen_lora/ckpt/latest" ] && [ -z "$(ls -A $O/alperen_lora/ckpt 2>/dev/null)" ]; then
    [ -d /content/VoxCPM ] || git clone -q --depth 1 https://github.com/OpenBMB/VoxCPM.git /content/VoxCPM
    (cd /content/VoxCPM && python scripts/train_voxcpm_finetune.py --config_path "$O/alperen_lora/lora.yaml")
  fi
  LORA_PATH=$(ls -dt "$O/alperen_lora/ckpt"/step_* "$O/alperen_lora/ckpt"/latest "$O/alperen_lora/ckpt" 2>/dev/null | head -1)
  echo "Using LoRA checkpoint: $LORA_PATH"

  echo "=== [2/3] Distillation v2 (Best-of-3, ö-start gate, 11-band timbre_z<=1.35, natural-pause gate, AudioVAE2 cache) ==="
  python -u -m pipeline.distill_v2 --me "$ME_DIR" --out "$O/me_distill_v2" \
    --n 1200 --k 3 --teacher voxcpm2 --lora "$LORA_PATH" --out_sr 48000 \
    --max_wer 0.06 --max_cer 0.03 --max_start_cer 0.15 --max_timbre_z 1.35 \
    --min_cps 14.0 --max_cps 19.8 --whisper large-v3-turbo --cache_audiovae2

  echo "=== [3/3] MMS Forced-Alignment Short-Utterance Miner (1-3 words, 0.35-1.6s, AudioVAE2 cache) ==="
  python -u -m pipeline.short_utterances --in_dir "$ME_DIR" "$O/me_distill_v2" --out "$O/me_short_mms" \
    --min_words 1 --max_words 3 --min_dur 0.35 --max_dur 1.60 --pad_ms 60.0 \
    --min_score 0.45 --max_per_phrase 5 --speaker 6 --cache_audiovae2
'
finish $R
