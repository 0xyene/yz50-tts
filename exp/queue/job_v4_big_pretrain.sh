#!/bin/bash
# Phase 3 (A100-80GB, 13.10 units/hr, ~3.5-4h = ~46-52 units):
# 131.8M ARFlowTTS (`--preset medium`) Big Foundation Pretrain on ~420h 48kHz AudioVAE2 corpus.
# Zero Mac upload! Pulls all AudioVAE2 tars straight from private `oxyene/yz50-v4-cache` at ~400 MB/s.
# Uses bf16 + torch.compile + async pinned prefetcher + batch_seconds=480 (10,000 steps = ~1,330h seen).
source /content/repo/exp/queue/common.sh
pip -q install vocos soundfile pyarrow huggingface_hub faster-whisper librosa 2>&1 | tail -1
mkdir -p /content/big_data/synth /content/big_data/real "$O/big_132m"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run ${HOURS:-6} bash -c '
  set -e
  cd /content/repo
  OUT="'"$O"'/big_132m"

  echo "=== [1/3] Pull ~420h AudioVAE2 shards from oxyene/yz50-v4-cache (~15s at 400 MB/s) ==="
  python -u -c "
import os, tarfile
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
files = set(api.list_repo_files(\"oxyene/yz50-v4-cache\", repo_type=\"dataset\"))
# Base 121h tar has synth/ and real/
p0 = hf_hub_download(\"oxyene/yz50-v4-cache\", \"data/v4_data_121h.tar\", repo_type=\"dataset\")
with tarfile.open(p0) as tf: tf.extractall(\"/content/big_data\")
# Extra scale-up tars
for rname, dest in [
    (\"data/alania_synth_20_50.tar\", \"/content/big_data/synth\"),
    (\"data/alania_synth_50_80.tar\", \"/content/big_data/synth\"),
    (\"data/freya_yodas_75h.tar\",    \"/content/big_data/real\"),
    (\"data/tsc_clean_60h.tar\",      \"/content/big_data/real\"),
]:
    if rname not in files:
        print(\"SKIP missing:\", rname); continue
    p = hf_hub_download(\"oxyene/yz50-v4-cache\", rname, repo_type=\"dataset\")
    tmp = \"/content/_extract_tmp\"
    os.makedirs(tmp, exist_ok=True)
    with tarfile.open(p) as tf: tf.extractall(tmp)
    for root, _, fns in os.walk(tmp):
        for fn in fns:
            if fn.endswith(\".npz\") and not fn.endswith(\".part.npz\"):
                src = os.path.join(root, fn)
                dst = os.path.join(dest, os.path.basename(root) + \"_\" + fn)
                os.replace(src, dst)
    print(\"Loaded:\", rname)
"
  echo "Synth shards: $(ls /content/big_data/synth/*.npz | wc -l) | Real shards: $(ls /content/big_data/real/*.npz | wc -l)"

  VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d " ")
  if [ "${VRAM_MB:-0}" -ge 40000 ]; then
    BS=480; STEPS=10000; EV=1000; WEV=2000; SV=2000
  else
    BS=240; STEPS=20000; EV=2000; WEV=4000; SV=4000
  fi
  echo "=== [2/3] Train 131.8M ARFlowTTS (medium, bf16, VRAM=${VRAM_MB}MB, BS=${BS}s x ${STEPS} steps = 1333h) ==="
  # Live background milestone uploader: pushes every saved step checkpoint straight to HF cache
  (
    seen=""
    while true; do
      sleep 300
      for p in "$OUT/ckpts"/ar_vae2_medium_420h_step*.pt; do
        [ -f "$p" ] || continue
        bn=$(basename "$p")
        case "$seen" in *"$bn"*) continue ;; esac
        python -u -c "
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj=\"$p\", path_in_repo=\"ckpt/milestones/$bn\", repo_id=\"oxyene/yz50-v4-cache\", repo_type=\"dataset\")
print(\"[bg-sync] uploaded ckpt/milestones/$bn\")
" && seen="$seen $bn" || true
      done
    done
  ) &
  SYNC_PID=$!
  trap "kill $SYNC_PID 2>/dev/null || true" EXIT

  python -u exp/lab_v4_codec.py \
    --run ar_vae2_medium_420h \
    --model ar_flow --preset medium --feat audiovae2 \
    --shard_dir /content/big_data/synth --issai_dir /content/big_data/real --real_frac 0.45 \
    --separate_real_speakers \
    --opt normuon --steps "$STEPS" --batch_seconds "$BS" --warmup 400 --decay_frac 0.2 \
    --input_noise 0.05 --patch 2 --ctc_upsample 2 --stop_pos_weight 5.0 \
    --canon --mhc_lanes 4 --backbone_text_drop 0.1 --cond_drop 0.0 \
    --flow_repeats 4 --ctc_weight 0.1 --n_steps 24 --temp 0.5 \
    --eval_every "$EV" --eval_wer_every "$WEV" --save_every "$SV" \
    --split pick --score 99 --samples --out "$OUT"

  kill $SYNC_PID 2>/dev/null || true

  echo "=== [3/3] Upload final 131.8M checkpoint + results to oxyene/yz50-v4-cache ==="
  python -u -c "
import os
from huggingface_hub import HfApi
api = HfApi()
for fn in [\"ar_vae2_medium_420h.pt\", \"results_v4.json\", \"ar_vae2_medium_420h.log\"]:
    p = os.path.join(\"$OUT\", fn)
    if os.path.exists(p):
        api.upload_file(path_or_fileobj=p, path_in_repo=f\"ckpt/{fn}\", repo_id=\"oxyene/yz50-v4-cache\", repo_type=\"dataset\")
        print(\"Uploaded ckpt/\" + fn)
"
'
finish $R
