#!/bin/bash
# Headless Colab GPU job: Alperen Voice Upgrade
#   [0/4] Encode real Alperen recordings (me_raw) -> AudioVAE2 .npz (speaker=6, leak-checked)
#   [1/4] On L4 (>=20GB VRAM): VoxCPM2 rank-32 LoRA fine-tune; on T4 (<20GB): skip LoRA -> zero-shot ref cloning
#   [2/4] Distillation v2 (Best-of-3, ö-start gate, 11-band timbre_z<=1.35, natural-pause gate, AudioVAE2 cache)
#   [3/4] MMS Forced-Alignment Short-Utterance Miner (1-3 words, 0.35-1.6s, AudioVAE2 cache)
source /content/repo/exp/queue/common.sh
pip -q install voxcpm soundfile pandas pyarrow datasets huggingface_hub transformers torchaudio faster-whisper librosa 2>&1 | tail -1
mkdir -p /content/me_data "$O/alperen_lora" "$O/me_real_audiovae2" "$O/me_distill_v2" "$O/me_short_mms"
ME_TAR=/content/me_raw.tar; [ -f "$ME_TAR" ] || ME_TAR=/content/in/me_raw.tar
tar -xf "$ME_TAR" -C /content/me_data
ME_DIR="/content/me_data/me_raw"
[ -d "$ME_DIR" ] || ME_DIR="/content/me_data"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run ${HOURS:-5} bash -c '
  set -e
  cd /content/repo
  O="'"$O"'"; ME_DIR="'"$ME_DIR"'"

  echo "=== [0/4] Encode real Alperen recordings -> AudioVAE2 (speaker=6, leak-checked) ==="
  python -u exp/queue/encode_me_real.py --me "$ME_DIR" --out "$O/me_real_audiovae2" --device cuda

  VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d " ")
  echo "Detected GPU VRAM: ${VRAM_MB:-0} MB"
  LORA_FLAG=""
  if [ "${VRAM_MB:-0}" -ge 20000 ]; then
    echo "=== [1/4] L4/24GB+ detected: Download VoxCPM2 + Train Rank-32 LoRA ==="
    VOX_DIR=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download(\"openbmb/VoxCPM2\"))")
    python -u -m pipeline.distill_v2 --me "$ME_DIR" --out "$O/alperen_lora" --out_sr 48000 --prep_lora "$VOX_DIR"
    if [ ! -d "$O/alperen_lora/ckpt/latest" ] && [ -z "$(ls -A $O/alperen_lora/ckpt 2>/dev/null)" ]; then
      [ -d /content/VoxCPM ] || git clone -q --depth 1 https://github.com/OpenBMB/VoxCPM.git /content/VoxCPM
      (cd /content/VoxCPM && python scripts/train_voxcpm_finetune.py --config_path "$O/alperen_lora/lora.yaml")
    fi
    LORA_PATH=$(ls -dt "$O/alperen_lora/ckpt"/step_* "$O/alperen_lora/ckpt"/latest "$O/alperen_lora/ckpt" 2>/dev/null | head -1)
    echo "Using LoRA checkpoint: $LORA_PATH"
    LORA_FLAG="--lora $LORA_PATH"
  else
    echo "=== [1/4] T4 (<20GB VRAM): skipping VoxCPM2 LoRA training, using zero-shot reference cloning ==="
  fi

  echo "=== [2/4] Distillation v2 (Best-of-3, ö-start gate, 11-band timbre_z<=1.35, natural-pause gate, AudioVAE2 cache) ==="
  DISTILL_N=500
  [ "${VRAM_MB:-0}" -ge 20000 ] && DISTILL_N=1000
  python -u -m pipeline.distill_v2 --me "$ME_DIR" --out "$O/me_distill_v2" \
    --n "$DISTILL_N" --k 3 --teacher voxcpm2 $LORA_FLAG --out_sr 48000 \
    --max_wer 0.06 --max_cer 0.03 --max_start_cer 0.15 --max_timbre_z 1.35 \
    --min_cps 14.0 --max_cps 19.8 --whisper large-v3-turbo --cache_audiovae2

  echo "=== [3/4] MMS Forced-Alignment Short-Utterance Miner (1-3 words, 0.35-1.6s, AudioVAE2 cache) ==="
  python -u -m pipeline.short_utterances --in_dir "$ME_DIR" "$O/me_distill_v2" --out "$O/me_short_mms" \
    --min_words 1 --max_words 3 --min_dur 0.35 --max_dur 1.60 --pad_ms 60.0 \
    --min_score 0.45 --max_per_phrase 5 --speaker 6 --cache_audiovae2
'
finish $R
