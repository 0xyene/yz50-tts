#!/bin/bash
# Phase 1 (T4 1.32 units/hr, ~6-8h): Scale AudioVAE2 corpus from 121h -> ~420h.
# Zero Mac upload! Streams directly from Hugging Face and pushes each finished tarball
# straight to private HF cache repo `oxyene/yz50-v4-cache` (data/*.tar).
source /content/repo/exp/queue/common.sh
pip -q install soundfile pyarrow huggingface_hub transformers librosa 2>&1 | tail -1
CACHE=/content/scale_cache
LEAK=/content/leak_cache
mkdir -p "$CACHE" "$LEAK" "$O/scale_reports"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

upload_src() {
  local name=$1 dir=$2 remote=$3
  tar -cf "/content/${name}.tar" -C "$CACHE" "$(basename "$dir")"
  python -u -c "
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj='/content/${name}.tar', path_in_repo='${remote}', repo_id='oxyene/yz50-v4-cache', repo_type='dataset')
print('Uploaded ${remote} cleanly!')
"
  rm -f "/content/${name}.tar"
}

exists_remote() {
  python -c "
from huggingface_hub import HfApi
files = set(HfApi().list_repo_files('oxyene/yz50-v4-cache', repo_type='dataset'))
raise SystemExit(0 if '$1' in files else 1)
"
}

run ${HOURS:-10} bash -c '
  set -e
  cd /content/repo
  CACHE="'"$CACHE"'"; LEAK="'"$LEAK"'"; O="'"$O"'"

  upload_src() {
    local name=$1 dir=$2 remote=$3
    tar -cf "/content/${name}.tar" -C "$CACHE" "$(basename "$dir")"
    python -u -c "
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj=\"/content/${name}.tar\", path_in_repo=\"${remote}\", repo_id=\"oxyene/yz50-v4-cache\", repo_type=\"dataset\")
print(\"Uploaded ${remote} cleanly!\")
"
    rm -f "/content/${name}.tar"
    cp "$dir"/*.json "$O/scale_reports/" 2>/dev/null || true
    rm -rf "$dir"
  }

  exists_remote() {
    python -c "
from huggingface_hub import HfApi
files = set(HfApi().list_repo_files(\"oxyene/yz50-v4-cache\", repo_type=\"dataset\"))
raise SystemExit(0 if \"$1\" in files else 1)
"
  }

  # 1. Alania synth shards 20..50 (~82h clean studio)
  if ! exists_remote "data/alania_synth_20_50.tar"; then
    echo "=== [1/4] alania_synth shards 20..50 (~82h studio AudioVAE2) ==="
    python -u -m pipeline.sources_v2 --source alania_synth --out "$CACHE/alania_synth_20_50" \
      --feat audiovae2 --fmt npz --shards 20 50 --hours 85 --edge_pad_ms 80 --min_snr 18 \
      --cache_dir "$LEAK" --device cuda
    upload_src alania_synth_20_50 "$CACHE/alania_synth_20_50" "data/alania_synth_20_50.tar"
  else
    echo "=== [1/4] data/alania_synth_20_50.tar already on HF — skipping ==="
  fi

  # 2. Alania synth shards 50..80 (~82h clean studio)
  if ! exists_remote "data/alania_synth_50_80.tar"; then
    echo "=== [2/4] alania_synth shards 50..80 (~82h studio AudioVAE2) ==="
    python -u -m pipeline.sources_v2 --source alania_synth --out "$CACHE/alania_synth_50_80" \
      --feat audiovae2 --fmt npz --shards 50 80 --hours 85 --edge_pad_ms 80 --min_snr 18 \
      --cache_dir "$LEAK" --device cuda
    upload_src alania_synth_50_80 "$CACHE/alania_synth_50_80" "data/alania_synth_50_80.tar"
  else
    echo "=== [2/4] data/alania_synth_50_80.tar already on HF — skipping ==="
  fi

  # 3. Freya YODAS-TR labeled (75h real conversational Turkish + official HuBERT-Large TTS contamination filter)
  if ! exists_remote "data/freya_yodas_75h.tar"; then
    echo "=== [3/4] freya_yodas 75h (real YODAS-TR + TTS contamination filter) ==="
    python -u -m pipeline.sources_v2 --source freya_yodas --out "$CACHE/freya_yodas_75h" \
      --feat audiovae2 --fmt npz --hours 75 --edge_pad_ms 80 --min_snr 16 \
      --tts_threshold 0.5 --cache_dir "$LEAK" --device cuda
    upload_src freya_yodas_75h "$CACHE/freya_yodas_75h" "data/freya_yodas_75h.tar"
  else
    echo "=== [3/4] data/freya_yodas_75h.tar already on HF — skipping ==="
  fi

  # 4. TSC Clean (60h real multi-speaker Turkish, MIT)
  if ! exists_remote "data/tsc_clean_60h.tar"; then
    echo "=== [4/4] tsc_clean 60h (real multi-speaker Turkish) ==="
    python -u -m pipeline.sources_v2 --source tsc_clean --out "$CACHE/tsc_clean_60h" \
      --feat audiovae2 --fmt npz --hours 60 --edge_pad_ms 80 --min_snr 18 \
      --cache_dir "$LEAK" --device cuda
    upload_src tsc_clean_60h "$CACHE/tsc_clean_60h" "data/tsc_clean_60h.tar"
  else
    echo "=== [4/4] data/tsc_clean_60h.tar already on HF — skipping ==="
  fi

  echo "=== PHASE 1 COMPLETE: ~420h AudioVAE2 corpus stored in oxyene/yz50-v4-cache ==="
'
finish $R
