#!/bin/bash
# Queue step 4: the v3 voice recipe on the new pretrain, then DPO on the winner, then naturalness + WER against shipped v3.
# Inputs: /content/in/pre.pt, /content/in/voice.tar (tokens me_read, me_distill, me_distill_slow).
source /content/repo/exp/queue/common.sh
mkdir -p /content/data && tar -xf /content/in/voice.tar -C /content/data
V=$O/voice; mkdir -p $V
ls $V/tts_v3_*.pt >/dev/null 2>&1 || run 4 python -u exp/voice_lab.py --pre /content/in/pre.pt --me_read /content/data/me_read \
  --distill /content/data/me_distill,/content/data/me_distill_slow --out $V --no_clean --steps 900 --steps_to_try 600 900 \
  --alphas 0.6 0.8 --cfgs 1.5
SFT=$(ls $V/tts_v3_*.pt | head -1); echo "voice winner: $SFT"
[ -n "$SFT" ] || { finish failed; exit; }
cp $SFT /content/sft.pt
run 6 env E=$O/posttrain V3=/content/sft.pt bash exp/run_posttrain_nodrive.sh
finish $R
