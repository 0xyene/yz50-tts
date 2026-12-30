#!/bin/bash
# Post-training for natural sound, one L4 session; every step skips itself when its output is already on Drive,
# so the cell can simply be run again after a disconnect.
#   1. pause data: the clones get pauses at inner commas / sentence ends (exp/pause_data.py)
#   2. pause fine-tune: the v3 recipe (exp/voice_lab.py) on the paused clones instead of the originals
#   3. preference pairs (exp/make_pairs.py) from shipped v3 and from the pause fine-tune
#   4. anchored DPO (exp/dpo.py) on both, checkpoints every 25 steps
#   5. naturalness + word errors on held-out Freya sentences for everything (exp/eval_nat.py)
D=/content/drive/MyDrive/yz50-demo-day; E=$D/experiments/posttrain; mkdir -p $E
cd /content/repo && git pull -q < /dev/null; git log --oneline -1
pip -q install faster-whisper jiwer librosa nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" 2>&1 | tail -1
mkdir -p /content/data; [ -d /content/data/alania ] || cp -r $D/tokens/alania /content/data/
V3=$D/experiments/voice3d/tts_v3_voice_distill_step00900_a0.6_cfg1.5.pt

# 1 (only with PAUSE=1: a recheck found clones with commas already pause like Alperen, 1.60 vs 1.47 per inner mark)
[ "$PAUSE" = 1 ] && for s in me_distill me_distill_slow; do
  [ -f $D/tokens/paused_$s/report.json ] || python -u -m exp.pause_data --src $D/tokens/$s/train_*.npz --out $D/tokens/paused_$s \
     --keep_all --max 100000 2>&1 | grep --line-buffered -E '"seen": [0-9]*000,|done|Error|Traceback'
done
# 2
[ "$PAUSE" = 1 ] && { ls $E/voice/tts_v3_*.pt >/dev/null 2>&1 || python -u exp/voice_lab.py --pre $D/experiments/big/big.pt --me_read $D/tokens/me_read \
  --distill $D/tokens/paused_me_distill,$D/tokens/paused_me_distill_slow --out $E/voice --no_clean --steps 900 \
  --steps_to_try 600 900 --alphas 0.6 0.8 --cfgs 1.5 2>&1 | grep --line-buffered -E 'winner|held-out|WER|Error|Traceback'; }
SFT=$(ls $E/voice/tts_v3_*.pt 2>/dev/null | head -1); ARMS=shipped; [ -n "$SFT" ] && ARMS="shipped pause"; echo "arms: $ARMS"
# 3 + 4
for arm in $ARMS; do
  CK=$V3; [ $arm = pause ] && CK=$SFT
  [ -f $E/pairs_$arm.json ] && [ -f $E/dpo_$arm/dpo_${arm}_hist.json ] && continue
  [ -f $E/pairs_${arm}_done ] || { python -u exp/make_pairs.py --ckpt $CK --texts $D/tokens/me_distill/train_*.jsonl \
      --out $E/pairs_$arm.npy --n_text 1200 --takes 8 --batch 48 2>&1 | grep --line-buffered -E '0/|done|Error|Traceback' && touch $E/pairs_${arm}_done; }
  python -u exp/dpo.py --ckpt $CK --pairs $E/pairs_$arm.npy --out $E/dpo_$arm --name dpo_$arm --steps 150 --batch 8 \
      --beta 0.05 --lr 3e-6 --save 25,50,75,100,150 2>&1 | grep --line-buffered -E 'step [0-9]*0 |pairs|Error|Traceback'
done
# 5
python -u exp/eval_nat.py --ckpts $V3 $SFT $E/dpo_shipped/*.pt $(ls $E/dpo_pause/*.pt 2>/dev/null) --out $E/eval --n_sent 150 2>&1 \
  | grep --line-buffered -E 'WER|Error|Traceback'
echo ALL DONE
