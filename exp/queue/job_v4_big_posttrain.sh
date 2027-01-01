#!/bin/bash
# Phase 4 (A100-80GB, 13.10 units/hr, ~1.5-2h = ~20-26 units):
# Build 3 dedicated 131.8M 48kHz Turkish flagships from `ckpt/ar_vae2_medium_420h.pt`:
#   1. tr_male_132m   (pure-male polish, zero female bleed)
#   2. tr_female_132m (pure-female expressive/emotional polish)
#   3. alperen_132m   (full-weight consistency voice-lock off pure-male base using real + Phase-2 cloned
#                      Alperen + MMS short utterances + male-only replay)
# Evaluated strictly on 1 single raw seed (seed=42, temp=0.5, 24 steps) on pick (99) + 11-band timbre_z + WavLM sim.
source /content/repo/exp/queue/common.sh
pip -q install vocos soundfile pyarrow huggingface_hub faster-whisper librosa transformers torchaudio 2>&1 | tail -1
mkdir -p /content/p4_data/synth /content/p4_data/real /content/p4_voice/me_real /content/me_data "$O/big_posttrain"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run ${HOURS:-4} bash -c '
  set -e
  cd /content/repo
  OUT="'"$O"'/big_posttrain"

  echo "=== [1/5] Pull 131.8M base ckpt + data + Alperen voice data from oxyene/yz50-v4-cache ==="
  python -u -c "
import os, shutil, tarfile
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
files = set(api.list_repo_files(\"oxyene/yz50-v4-cache\", repo_type=\"dataset\"))
shutil.copy(hf_hub_download(\"oxyene/yz50-v4-cache\", \"ckpt/ar_vae2_medium_420h.pt\", repo_type=\"dataset\"), \"/content/base_132m.pt\")
shutil.copy(hf_hub_download(\"oxyene/yz50-v4-cache\", \"voice/me_real_0000.npz\", repo_type=\"dataset\"), \"/content/p4_voice/me_real/me_real_0000.npz\")
with tarfile.open(hf_hub_download(\"oxyene/yz50-v4-cache\", \"voice/me_raw.tar\", repo_type=\"dataset\")) as tf:
    tf.extractall(\"/content/me_data\")
if \"voice/me_distill_v2_iso.tar\" in files:
    with tarfile.open(hf_hub_download(\"oxyene/yz50-v4-cache\", \"voice/me_distill_v2_iso.tar\", repo_type=\"dataset\")) as tf:
        tf.extractall(\"/content/p4_voice\")
    print(\"Loaded Phase-2 cloned Alperen voice shards!\")
with tarfile.open(hf_hub_download(\"oxyene/yz50-v4-cache\", \"data/v4_data_121h.tar\", repo_type=\"dataset\")) as tf:
    tf.extractall(\"/content/p4_data\")
"
  ME_DIR="/content/me_data/me_raw"; [ -d "$ME_DIR" ] || ME_DIR="/content/me_data"

  # Split 121h shards strictly into pure Male ({2,4}) and pure Female ({5,7}) — zero cross-gender bleed
  python -u exp/queue/split_gender_shards.py \
    --src_dirs /content/p4_data/synth /content/p4_data/real \
    --male_out /content/p4_data/male --female_out /content/p4_data/female

  echo "=== [2/5] Flagship Male (tr_male_132m — pure-male expressive polish, 800 steps) ==="
  MALE_CKPT="$OUT/tr_male_132m.pt"
  if [ ! -f "$MALE_CKPT" ]; then
    python -u exp/posttrain_v4.py --stage anneal --ckpt /content/base_132m.pt \
      --out "$OUT" --run tr_male_132m \
      --target_data /content/p4_data/male \
      --speaker 4 --steps 800 --batch_size 16 --lr 4e-5 --schedule cosine \
      --eval_every 200 --save_every 400 --resume
  fi

  echo "=== [3/5] Flagship Female (tr_female_132m — pure-female expressive polish, 800 steps) ==="
  FEMALE_CKPT="$OUT/tr_female_132m.pt"
  if [ ! -f "$FEMALE_CKPT" ]; then
    python -u exp/posttrain_v4.py --stage anneal --ckpt /content/base_132m.pt \
      --out "$OUT" --run tr_female_132m \
      --target_data /content/p4_data/female \
      --speaker 5 --steps 800 --batch_size 16 --lr 4e-5 --schedule cosine \
      --eval_every 200 --save_every 400 --resume
  fi

  echo "=== [4/5] Alperen 132M (full-weight consistency voice-lock off pure-Male base + male-only replay) ==="
  VOICE_TARGETS=("/content/p4_voice/me_real")
  [ -n "$(ls /content/p4_voice/voice_iso/me_distill_audiovae2/*.npz 2>/dev/null)" ] && VOICE_TARGETS+=("/content/p4_voice/voice_iso/me_distill_audiovae2")
  SHORT_DIR="/content/p4_voice/voice_iso/me_short_audiovae2"

  ALP_S2="$OUT/alperen_132m_voice_lock.pt"
  if [ ! -f "$ALP_S2" ]; then
    python -u exp/posttrain_v4.py --stage voice_lock --ckpt "$MALE_CKPT" \
      --out "$OUT" --run alperen_132m_voice_lock \
      --target_data "${VOICE_TARGETS[@]}" \
      --replay_data /content/p4_data/male \
      --speaker 6 --replay_frac 0.45 --w_vel 0.5 \
      --steps 800 --batch_size 16 --lr 4e-5 --schedule cosine \
      --eval_every 200 --save_every 400 --patience 3 --resume
  fi

  ALP_FINAL="$ALP_S2"
  if [ -n "$(ls "$SHORT_DIR"/*.npz 2>/dev/null)" ]; then
    ALP_S3="$OUT/alperen_132m_final.pt"
    if [ ! -f "$ALP_S3" ]; then
      python -u exp/posttrain_v4.py --stage short_sft --ckpt "$ALP_S2" \
        --out "$OUT" --run alperen_132m_final \
        --target_data "$SHORT_DIR" \
        --replay_data "${VOICE_TARGETS[@]}" /content/p4_data/male \
        --speaker 6 --replay_frac 0.50 --w_vel 0.25 \
        --steps 400 --batch_size 16 --lr 3e-5 --schedule cosine \
        --eval_every 100 --save_every 200 --patience 3 --resume
    fi
    ALP_FINAL="$ALP_S3"
  fi

  echo "=== [5/5] Strict 1-seed Eval (temp=0.5, 24 steps, pick 99 + timbre_z + voice_sim + WAVs) ==="
  python -u exp/queue/eval_posttrain.py --out "$OUT" --me_raw "$ME_DIR" \
    --ckpts "tr_male_132m=$MALE_CKPT" "tr_female_132m=$FEMALE_CKPT" "alperen_132m=$ALP_FINAL" \
    --n_sent 99 --device cuda --temp 0.5 --n_steps 24 --spk_map "tr_male_132m=4" "tr_female_132m=5" "alperen_132m=6"

  echo "=== Upload all 3 132M flagship checkpoints + eval to oxyene/yz50-v4-cache ==="
  python -u -c "
import os
from huggingface_hub import HfApi
api = HfApi()
for fn in [\"tr_male_132m.pt\", \"tr_female_132m.pt\", os.path.basename(\"$ALP_FINAL\"), \"posttrain_eval.json\"]:
    p = os.path.join(\"$OUT\", fn)
    if os.path.exists(p):
        api.upload_file(path_or_fileobj=p, path_in_repo=f\"ckpt/{fn}\", repo_id=\"oxyene/yz50-v4-cache\", repo_type=\"dataset\")
        print(\"Uploaded ckpt/\" + fn)
"
'
finish $R
