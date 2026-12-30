#!/bin/bash
# v4 Stage 1: a short, equal-budget screening of model variants on a Colab GPU with Drive mounted. About 2 epochs of 71 h
# Alania each; keep every close contender for Stage 2. Only what you name is run, so you decide the GPU time.
#
#   !bash /content/repo/exp/run_v4_stage1.sh                                  all variants, one after the other
#   !bash /content/repo/exp/run_v4_stage1.sh ar_base ar_normuon f5_flow       only these
#   !DRY_RUN=1 bash /content/repo/exp/run_v4_stage1.sh                        print the commands, run nothing
#   !STEPS=6400 BATCH_SECONDS=80 bash /content/repo/exp/run_v4_stage1.sh ar_base    the same 142 h of audio on a T4
#
# ar_base         ARFlowTTS, Muon, input noise 0.05: the control
# ar_normuon      ar_base with NorMuon
# ar_ctc          ar_base + character CTC loss 0.1
# ar_canon        ar_base + Canon layers
# ar_mhc4         ar_base + 4 residual lanes (mHC)
# ar_dual_cfg_r4  NorMuon + text dropout in the whole backbone (guidance = text against no text), 4 noise draws per patch, CTC 0.1
# f5_flow         F5AlignedFlowTTS (non-autoregressive, text aligned to the Mel frames), NorMuon, Canon, CTC 0.05
# dual_ar_mimi16  the Mimi-16 codec model, NorMuon
# ar_real_mix     ar_flow on 80% Alania + 20% real ISSAI speech, NorMuon + REAL_MIX_FLAGS (default: Canon, mHC-4, CTC 0.1).
#                 To see what the real speech does, set REAL_MIX_FLAGS to the flags of a run you also have without it,
#                 for example REAL_MIX_FLAGS="" against ar_normuon
# ar_vae2_frontier  ARFlowTTS on frozen AudioVAE2 latents (25 Hz x 64, 48 kHz out; 12.5 AR steps per second, CTC at 25 Hz): NorMuon, Canon,
#                 mHC-4, text guidance through the whole backbone, 4 noise draws, CTC 0.1, shortcut flow -> 8 sampling steps
# ar_vae2_real    ar_vae2_frontier on 85% Alania + 15% real studio speech with natural pauses (antalia-voice-corpus)
# f5_mas_shortcut  F5AlignedFlowTTS on AudioVAE2 latents with durations from monotonic alignment search and shortcut flow (8 steps)
# f5_mas_pure     F5AlignedFlowTTS on AudioVAE2 + MAS with pure flow matching (no premature shortcut, 16 Euler steps; fixes 2.50 UTMOS)
# ar_vae2_fixed   ARFlowTTS on AudioVAE2 with rescaled stop_pos_weight=5.0 + pure flow matching (16 steps; fixes 10.4% WER / 26.3 cps)
# Optional REAL_SHARDS_DIR (e.g. Drive cache_v4_audiovae2/alania_captions) + REAL_FRAC (default 0.35) mixes real speech into *_pure/*_fixed.
# The three AudioVAE2 runs share one more feature cache, $CACHE/audiovae2: the first of them downloads and encodes Alania again.
#
# Settings (environment, whole numbers): STEPS=4000 BATCH_SECONDS=320 (A100: 4000 x 320 s = 355 h ~ 5 epochs, letting
# train/val divergence show clearly while --save_every saves bf16 EMA milestone checkpoints every 1,000 steps),
# EVAL_EVERY=500, EVAL_WER_EVERY=1000 (pick25 spoken and judged; 0 = off), SAVE_EVERY=1000, ISSAI_HOURS=30, OUT, CACHE, DRIVE_DIR.
# Every run is scored on pick (99 sentences, never the held-out 396). Results go to Drive experiments/v4_stage1. Run it
# again after a lost session: finished runs are skipped, a stopped one goes on from its last eval.
set -uo pipefail

ALL="ar_base ar_normuon ar_ctc ar_canon ar_mhc4 ar_dual_cfg_r4 f5_flow dual_ar_mimi16 ar_real_mix ar_vae2_frontier ar_vae2_real f5_mas_shortcut f5_mas_pure ar_vae2_fixed"
D=${DRIVE_DIR:-/content/drive/MyDrive/yz50-demo-day}
OUT=${OUT:-$D/experiments/v4_stage1}
CACHE=${CACHE:-/content/cache_v4}
STEPS=${STEPS:-4000}
BATCH_SECONDS=${BATCH_SECONDS:-320}
ISSAI_HOURS=${ISSAI_HOURS:-30}
REAL_MIX_FLAGS=${REAL_MIX_FLAGS---canon --mhc_lanes 4 --ctc_weight 0.1}
DRY_RUN=${DRY_RUN:-}

die() { echo "error: $*" >&2; exit 2; }

# ---------------------------------------------------------------- what to run (checked before anything is installed)
TODO=''
for x in "$@"; do
  case "$x" in
    -h|--help) sed -n '2,/^set /p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) case " $ALL " in *" $x "*) TODO="$TODO $x" ;; *) die "unknown run '$x', choose from: $ALL" ;; esac ;;
  esac
done
TODO=${TODO:- $ALL}
for v in STEPS BATCH_SECONDS; do
  case "${!v}" in ''|*[!0-9]*|0*) die "$v must be a whole number above 0, not '${!v}'" ;; esac
done
part() { echo $(( STEPS / $1 > 0 ? STEPS / $1 : 1 )); }
EVAL_EVERY=${EVAL_EVERY:-$(part 8)}
EVAL_WER_EVERY=${EVAL_WER_EVERY:-$(part 4)}
SAVE_EVERY=${SAVE_EVERY:-$(part 4)}

cd "$(dirname "$0")/.." || exit 2
echo "to run:$TODO | $STEPS steps x $BATCH_SECONDS s = $((STEPS * BATCH_SECONDS / 3600)) h of audio each"
if [ -z "$DRY_RUN" ]; then
  [ -d "$D" ] || die "$D not found. Mount Drive first, otherwise the results are lost with the VM."
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || die 'no GPU'
  pip -q install faster-whisper jiwer vocos librosa nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" 2>&1 | tail -1
  mkdir -p "$OUT" "$CACHE"
fi

run() {        # run LOGFILE COMMAND...: everything to the log, the interesting lines to the screen, the command's exit code back
  local log=$1; shift
  if [ -n "$DRY_RUN" ]; then printf '%q ' "$@"; echo; return 0; fi
  "$@" 2>&1 | tee -a "$log" | grep --line-buffered -vE 'it/s|%\||Warning|^ *$'
  return "${PIPESTATUS[0]}"
}

finished() {   # is this run in the results file, trained with this budget and scored?
  python3 - "$OUT/results_v4.json" "$1" "$STEPS" "$BATCH_SECONDS" <<'PY'
import json, os, sys
path, run, steps, batch = sys.argv[1:]
r = json.load(open(path)).get(run, {}) if os.path.exists(path) else {}
sys.exit(0 if r.get('score') and (r['steps'], r['batch_seconds']) == (int(steps), float(batch)) else 1)
PY
}

train() {      # train RUN MODEL OPTIMISER [extra flags]
  local name=$1 model=$2 opt=$3; shift 3
  if [ -z "$DRY_RUN" ] && finished "$name"; then echo "$name: done"; return 0; fi
  run "$OUT/$name.console.log" python -u exp/lab_v4_codec.py --run "$name" --model "$model" --opt "$opt" --preset small \
    --alania 1 21 --steps "$STEPS" --batch_seconds "$BATCH_SECONDS" --eval_every "$EVAL_EVERY" --eval_wer_every "$EVAL_WER_EVERY" \
    --save_every "$SAVE_EVERY" --split pick --score 99 --cache "$CACHE" --out "$OUT" "$@"
}

AR="--input_noise 0.05"
VAE_AR="--feat audiovae2 --patch 2 --ctc_upsample 2 --canon --mhc_lanes 4 --backbone_text_drop 0.1 --cond_drop 0.0 --flow_repeats 4 --ctc_weight 0.1 --shortcut --n_steps 8"
VAE_AR_FIXED="--feat audiovae2 --patch 2 --ctc_upsample 2 --stop_pos_weight 5.0 --canon --mhc_lanes 4 --backbone_text_drop 0.1 --cond_drop 0.0 --flow_repeats 4 --ctc_weight 0.1 --n_steps 16"
REAL_OPT=()
if [ -n "${REAL_SHARDS_DIR:-}" ]; then
  REAL_OPT=(--issai_dir "$REAL_SHARDS_DIR" --real_frac "${REAL_FRAC:-0.35}")
fi
FAILED=''
for x in $TODO; do
  echo "== $x $(date '+%H:%M')"
  case $x in
    ar_base)        train $x ar_flow muon $AR ;;
    ar_normuon)     train $x ar_flow normuon $AR ;;
    ar_ctc)         train $x ar_flow muon $AR --ctc_weight 0.1 ;;
    ar_canon)       train $x ar_flow muon $AR --canon ;;
    ar_mhc4)        train $x ar_flow muon $AR --mhc_lanes 4 ;;
    ar_dual_cfg_r4) train $x ar_flow normuon $AR --backbone_text_drop 0.1 --cond_drop 0.0 --flow_repeats 4 --ctc_weight 0.1 ;;
    f5_flow)        train $x f5_flow normuon --canon --ctc_weight 0.05 ;;
    dual_ar_mimi16) train $x dual_ar_mimi16 normuon ;;
    ar_real_mix)    train $x ar_flow normuon $AR $REAL_MIX_FLAGS --issai "$ISSAI_HOURS" --real_frac 0.2 ;;
    ar_vae2_frontier) train $x ar_flow normuon $AR $VAE_AR ;;
    ar_vae2_real)   train $x ar_flow normuon $AR $VAE_AR --antalia_voice --real_frac 0.15 ;;
    f5_mas_shortcut) train $x f5_flow normuon --feat audiovae2 --use_mas --shortcut --n_steps 8 --canon --ctc_weight 0.05 ;;
    f5_mas_pure)    train $x f5_flow normuon --feat audiovae2 --use_mas --n_steps 16 --canon --ctc_weight 0.05 ${REAL_OPT[@]+"${REAL_OPT[@]}"} ;;
    ar_vae2_fixed)  train $x ar_flow normuon $AR $VAE_AR_FIXED ${REAL_OPT[@]+"${REAL_OPT[@]}"} ;;
  esac || { echo "!! $x failed, see its console log in $OUT"; FAILED="$FAILED $x"; }
done

# ---------------------------------------------------------------- summary
[ -n "$DRY_RUN" ] && exit 0
if [ -f "$OUT/results_v4.json" ]; then
  echo
  python3 - "$OUT/results_v4.json" <<'PY' | tee "$OUT/stage1_table.md"
import json, sys
sys.path.insert(0, 'exp')
import lab_v4_codec
print(lab_v4_codec.results_table(json.load(open(sys.argv[1]))))
PY
fi
[ -z "$FAILED" ] || { echo "failed:$FAILED"; exit 1; }
