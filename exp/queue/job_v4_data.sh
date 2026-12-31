#!/bin/bash
# Headless Colab L4 job: Build 60/40 Naturalness AudioVAE2 (.npz) data cache via Data Engine v2.
# Uses shipped pipeline/data/yodas3_tr_index.json.gz HTTP byte-range seeker for YODAS3.1 (zero 478 GB download).
# Est. L4 time: ~2-3 h (~5.5-8 units). Output size: ~1.8 GB float16 AudioVAE2 latents in $O/cache_v4_audiovae2.
source /content/repo/exp/queue/common.sh
pip -q install soundfile pandas pyarrow datasets huggingface_hub transformers safetensors 2>&1 | tail -1
CACHE="$O/cache_v4_audiovae2"
LEAK="$O/cache_leak_eval"
mkdir -p "$CACHE" "$LEAK"

run ${HOURS:-5} bash -c '
  set -e
  cd /content/repo
  CACHE="'"$CACHE"'"; LEAK="'"$LEAK"'"
  if [ -f "$CACHE/antalia_voice/antalia_voice_0000.npz" ]; then
    echo "=== [1/5] antalia_voice: already cached, skipping ==="
  else
    echo "=== [1/5] antalia_voice (5h studio 48kHz natural pauses) ==="
    python -u -m pipeline.sources_v2 --source antalia_voice --out "$CACHE/antalia_voice" --feat audiovae2 --fmt npz --hours 5 --edge_pad_ms 80 --min_snr 15 --cache_dir "$LEAK" --device cuda
  fi
  if [ -f "$CACHE/emotional_tr/emotional_tr_0007.npz" ]; then
    echo "=== [2/5] emotional_tr: already cached (8 shards), skipping ==="
  else
    echo "=== [2/5] emotional_tr (15h 48kHz Apache-2.0 8 emotions + 4 styles) ==="
    python -u -m pipeline.sources_v2 --source emotional_tr --out "$CACHE/emotional_tr" --feat audiovae2 --fmt npz --hours 15 --edge_pad_ms 80 --min_snr 15 --cache_dir "$LEAK" --device cuda
  fi
  if [ -f "$CACHE/omnivoice_tr/omnivoice_tr_0002.npz" ]; then
    echo "=== [3/5] omnivoice_tr: already cached (3 shards), skipping ==="
  else
    echo "=== [3/5] omnivoice_tr (15h CC-BY-4.0 conversational w/ sighs & hesitations) ==="
    python -u -m pipeline.sources_v2 --source omnivoice_tr --out "$CACHE/omnivoice_tr" --feat audiovae2 --fmt npz --hours 15 --edge_pad_ms 80 --min_snr 15 --cache_dir "$LEAK" --device cuda
  fi
  echo "=== [4/5] alania_captions (35h YODAS3.1 real Turkish via byte-range index + TTS-contamination filter) ==="
  python -u -m pipeline.sources_v2 --source alania_captions --out "$CACHE/alania_captions" --feat audiovae2 --fmt npz --hours 35 --edge_pad_ms 80 --min_snr 15 --min_bw 15000 --cache_dir "$LEAK" --device cuda
  echo "=== [5/5] alania_synth (90h clean Alania shards 1..26) ==="
  python -u -m pipeline.sources_v2 --source alania_synth --out "$CACHE/alania_synth" --feat audiovae2 --fmt npz --shards 1 26 --hours 90 --edge_pad_ms 80 --min_snr 15 --cache_dir "$LEAK" --device cuda
'
finish $R
