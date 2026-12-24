#!/bin/bash
# Does more of Alperen's voice help? Two fine-tunes that differ only in the distilled clips, then both scored against v1.
#   bash train/finetune_distill.sh ROOT        (from the repo root; run again to continue after a stop)
# ROOT needs tokens/alania, tokens/me_read, tokens/me_distill, ckpt/pretrain_last.pt and ckpt/finetune_c_step01500.pt (links are fine).
# Everything it makes has a new name; v1 is only read.
set -e
R=$1
for f in tokens/alania/train_00001.npz tokens/me_read/train_read.npz tokens/me_read/val.npz tokens/me_distill/train_00000.npz ckpt/pretrain_last.pt ckpt/finetune_c_step01500.pt; do
  [ -e "$R/$f" ] || { echo "missing: $R/$f"; exit 1; }
done
[ -e "$R/ckpt/v2_clean_step01500.pt" ]   || python train/run.py v2_1_finetune_clean --root "$R"
[ -e "$R/ckpt/v2_distill_step01500.pt" ] || python train/run.py v2_1_finetune_clean --root "$R" "RUN='v2_distill'" \
  "EXTRA=[(f'{ROOT}/tokens/me_read', 20), (f'{ROOT}/tokens/me_distill', 1)]"
# alpha 1.0 = the fine-tune itself, below 1.0 = mixed with the pretrained weights
python train/run.py v2_2_blend_eval --root "$R" "ALPHAS=[0.7, 0.85, 1.0]" \
  "BLEND=[V1, 'v2_clean_step00300', 'v2_clean_step01500', 'v2_distill_step00300', 'v2_distill_step00900', 'v2_distill_step01500']"
