#!/bin/bash
# Phase 2 (T4 1.32/hr or L4 2.73/hr): 4-subprocess RAM-isolated VoxCPM2 48 kHz Alperen voice cloning.
# Zero Mac upload! Pulls voice/me_raw.tar from private oxyene/yz50-v4-cache and pushes
# voice/me_distill_v2_iso.tar (AudioVAE2 .npz + MMS short .npz + sample listen wavs) straight back to HF!
source /content/repo/exp/queue/common.sh
pip -q install voxcpm soundfile pyarrow huggingface_hub transformers torchaudio faster-whisper librosa 2>&1 | tail -1
mkdir -p /content/me_data /content/iso_work "$O/voice_iso"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run ${HOURS:-6} bash -c '
  set -e
  cd /content/repo
  WORK="/content/iso_work"
  O="'"$O"'"

  echo "=== Pull me_raw.tar from oxyene/yz50-v4-cache ==="
  python -u -c "
from huggingface_hub import hf_hub_download
p = hf_hub_download(\"oxyene/yz50-v4-cache\", \"voice/me_raw.tar\", repo_type=\"dataset\")
import shutil; shutil.copy(p, \"/content/me_raw.tar\")
"
  tar -xf /content/me_raw.tar -C /content/me_data
  ME_DIR="/content/me_data/me_raw"; [ -d "$ME_DIR" ] || ME_DIR="/content/me_data"

  VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d " ")
  LORA_FLAG=""
  CLONE_N=1000
  if [ "${VRAM_MB:-0}" -ge 20000 ]; then
    CLONE_N=1500
    echo "=== [1b] L4/A100 (>=20GB) detected: Train VoxCPM2 rank-32 LoRA on Alperen ==="
    VOX_DIR=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download(\"openbmb/VoxCPM2\"))")
    python -u -m pipeline.distill_v2 --me "$ME_DIR" --out "$WORK/alperen_lora" --out_sr 48000 --prep_lora "$VOX_DIR"
    [ -d /content/VoxCPM ] || git clone -q --depth 1 https://github.com/OpenBMB/VoxCPM.git /content/VoxCPM
    (cd /content/VoxCPM && python scripts/train_voxcpm_finetune.py --config_path "$WORK/alperen_lora/lora.yaml")
    LORA_PATH=$(ls -dt "$WORK/alperen_lora/ckpt"/step_* "$WORK/alperen_lora/ckpt"/latest "$WORK/alperen_lora/ckpt" 2>/dev/null | head -1)
    LORA_FLAG="--lora $LORA_PATH"
  fi

  echo "=== [1/5] Subprocess 1: Prompts + 22s Reference Audio ==="
  python -u exp/queue/distill_v2_iso.py --step prompts --me "$ME_DIR" --out "$WORK/distill" --n "$CLONE_N" --k 2

  echo "=== [2/5] Subprocess 2: VoxCPM2 Clone Only (peak RAM <6GB) ==="
  python -u exp/queue/distill_v2_iso.py --step clone --me "$ME_DIR" --out "$WORK/distill" --n "$CLONE_N" --k 2 $LORA_FLAG

  echo "=== [3/5] Subprocess 3: Whisper + 11-band timbre_z<=1.40 + F0 [92..138 Hz] + ö-start Filter ==="
  python -u exp/queue/distill_v2_iso.py --step filter --me "$ME_DIR" --out "$WORK/distill" --n "$CLONE_N" --k 2 \
    --min_f0 92 --max_f0 138 --max_timbre_z 1.40 --max_wer 0.06 --max_cer 0.03
  rm -rf "$WORK/distill/raw_wav"

  echo "=== [4/5] Subprocess 4: AudioVAE2 Encode Winners + MMS Short-Utterance Miner ==="
  python -u exp/queue/distill_v2_iso.py --step encode --me "$ME_DIR" --out "$WORK/distill"
  python -u -m pipeline.short_utterances --in_dir "$ME_DIR" "$WORK/distill" --out "$WORK/me_short_mms" \
    --min_words 1 --max_words 3 --min_dur 0.35 --max_dur 1.60 --pad_ms 60.0 \
    --min_score 0.45 --max_per_phrase 5 --speaker 6 --cache_audiovae2

  echo "=== [5/5] Pack & Upload voice/me_distill_v2_iso.tar to oxyene/yz50-v4-cache ==="
  mkdir -p "$O/voice_iso/me_distill_audiovae2" "$O/voice_iso/me_short_audiovae2" "$O/voice_iso/listen"
  cp "$WORK/distill/audiovae2"/* "$O/voice_iso/me_distill_audiovae2/"
  cp "$WORK/me_short_mms/audiovae2"/* "$O/voice_iso/me_short_audiovae2/" 2>/dev/null || true
  cp "$WORK/distill/metadata.jsonl" "$O/voice_iso/" 2>/dev/null || true
  ls "$WORK/distill/wav"/*.wav 2>/dev/null | head -12 | xargs -I{} cp {} "$O/voice_iso/listen/" || true
  tar -cf /content/me_distill_v2_iso.tar -C "$O" voice_iso
  python -u -c "
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj=\"/content/me_distill_v2_iso.tar\", path_in_repo=\"voice/me_distill_v2_iso.tar\", repo_id=\"oxyene/yz50-v4-cache\", repo_type=\"dataset\")
print(\"Uploaded voice/me_distill_v2_iso.tar cleanly!\")
"
'
finish $R
