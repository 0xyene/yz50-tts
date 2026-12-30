#!/bin/bash
# Same post-training run as exp/run_posttrain.sh (shipped arm only) but with no Google Drive mount:
#   v3 comes from Hugging Face, the sentences from exp/data/posttrain_texts.jsonl, and every output in /content/posttrain
#   is copied to the HF repo folder posttrain/ every 10 minutes and at the end only with HF_WRITE=1 (needs a write HF_TOKEN;
#   the Colab Secrets token is read-only). Without it the results stay on the runtime: show them with exp/show_eval.py.
#   A rerun first pulls what is already on HF, so steps that finished are skipped.
set -o pipefail
R=oxyene/yz50-tts; E=${E:-/content/posttrain}; mkdir -p $E
cd /content/repo && git pull -q < /dev/null; git log --oneline -1
pip -q install faster-whisper jiwer librosa nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" 2>&1 | tail -1
SHIP=$(python -c "from huggingface_hub import hf_hub_download as h; print(h('$R','tts_v3_voice_distill_step00900_a0.6_cfg1.5.pt'))")
V3=${V3:-$SHIP}   # the model to post-train (default: shipped v3); SHIP is always scored for comparison
python - <<PY
from huggingface_hub import snapshot_download
try: snapshot_download('$R', allow_patterns='posttrain/*', local_dir='/content') if '$E' == '/content/posttrain' else None
except Exception as e: print('nothing on HF yet', e)
PY
sync_up() { python - <<PY
from huggingface_hub import upload_folder
upload_folder(repo_id='$R', folder_path='$E', path_in_repo='posttrain', commit_message='post-training (DPO) outputs')
print('synced to HF')
PY
}
SYNC=$$; [ "$HF_WRITE" = 1 ] && { ( while sleep 600; do sync_up >/dev/null 2>&1; done ) & SYNC=$!; }
arm=shipped
[ -f $E/pairs_${arm}_done ] || { python -u exp/make_pairs.py --ckpt $V3 --texts exp/data/posttrain_texts.jsonl \
    --out $E/pairs_$arm.npy --n_text ${NTEXT:-480} --takes 6 --batch 48 --whisper large-v3-turbo 2>&1 | grep --line-buffered -E '0/|done|Error|Traceback' && touch $E/pairs_${arm}_done; }
[ -f $E/pairs_${arm}_done ] || { echo "no pairs, stopping"; [ "$HF_WRITE" = 1 ] && kill $SYNC; exit 1; }
[ -f $E/dpo_$arm/dpo_${arm}_hist.json ] || python -u exp/dpo.py --ckpt $V3 --pairs $E/pairs_$arm.npy --out $E/dpo_$arm --name dpo_$arm \
    --steps 150 --batch 8 --beta 0.05 --lr 3e-6 --save 25,50,75,100,150 2>&1 | grep --line-buffered -E 'step [0-9]*0 |pairs|Error|Traceback'
python -u exp/eval_nat.py --ckpts $(echo $SHIP $V3 | tr ' ' '\n' | sort -u) $E/dpo_$arm/*.pt --out $E/eval --n_sent 150 2>&1 | grep --line-buffered -E 'WER|Error|Traceback'
[ "$HF_WRITE" = 1 ] && { kill $SYNC; sync_up; }
echo ALL DONE
