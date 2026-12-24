#!/bin/bash
# More pretraining speech, made on a GPU (Colab): real speech from ISSAI, then the Alania files pretraining did not use.
#   bash pipeline/gpu_data.sh OUT [FIRST_FILE ONE_PAST_LAST]          # default Alania files 101..654, about 2,000 h
# Writes OUT/real_issai and OUT/alania_more as train_*.npz + .jsonl. Stop it at any time; a rerun goes on where it stopped.
# Set HF_TOKEN if you have one: Hugging Face slows down large downloads without a login.
set -euo pipefail
OUT=$1; A=${2:-101}; B=${3:-655}
cd "$(dirname "$0")/.."
python -m pipeline.scrape --source issai --out "$OUT/real_issai" --no_mos
python -m pipeline.scrape --source alania --shards "$A" "$B" --out "$OUT/alania_more"
