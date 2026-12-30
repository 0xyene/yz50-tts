#!/bin/bash
# The data lake's new sets, made on a GPU (Colab). Each goes to its own folder under OUT, which nothing else uses.
#   bash pipeline/gpu_data.sh OUT [step ...]          # steps: yodas3 emotional omnivoice alania issai (default: the first four)
# Stop it at any time: a rerun goes on where it stopped (finished files are skipped). Set HF_TOKEN (Colab Secrets) if you
# have one: Hugging Face slows down anonymous downloads. Every clip's .jsonl line has `pauses`, so training can pick clips.
set -euo pipefail
OUT=$1; shift; STEPS=${*:-yodas3 emotional omnivoice alania}
cd "$(dirname "$0")/.."
for s in $STEPS; do case $s in
  # real YouTube Turkish with natural pauses, 385 h (clean tier); fetches only the chosen recordings, about 190 GB
  yodas3)    python -m pipeline.scrape --source yodas3 --tier clean --out "$OUT/real_yodas3" ;;
  # synthetic, 5 voices, 8 emotions, laughs, whispers, sighs; 101 h, Apache-2.0
  emotional) python -m pipeline.scrape --source hf --repo atasoglu/turkish-emotional-speech-100h --text_col text_spoken --gender_col gender \
               --licence Apache-2.0 --out "$OUT/emotional_tr" ;;
  # synthetic conversational speech with sighs and hesitations, about 61 h, CC BY 4.0 ([tags] removed from the text)
  omnivoice) python -m pipeline.scrape --source hf --repo SynDataLab-EN/omnivoice-tr --strip_tags --licence CC-BY-4.0 --out "$OUT/omnivoice_tr" ;;
  # the Alania files pretraining did not use, about 2,000 h; keep the clips that pause (see `pauses`)
  alania)    python -m pipeline.scrape --source alania --shards 101 655 --out "$OUT/alania_more" ;;
  issai)     python -m pipeline.scrape --source issai --out "$OUT/real_issai" --no_mos ;;
  *) echo "unknown step $s"; exit 1 ;;
esac; done
