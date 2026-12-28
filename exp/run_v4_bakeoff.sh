#!/bin/bash
# v4 bake-off on a browser Colab A100 with Drive mounted. Only what you name is run, so you decide the GPU time.
#
#   !bash /content/repo/exp/run_v4_bakeoff.sh                                    everything: the v3 check, then all four runs
#   !bash /content/repo/exp/run_v4_bakeoff.sh --skip_v3                          all four runs
#   !bash /content/repo/exp/run_v4_bakeoff.sh v3_check                           only the v3 check
#   !bash /content/repo/exp/run_v4_bakeoff.sh ar_flow_base ar_flow_frontier      only these two
#   !DRY_RUN=1 bash /content/repo/exp/run_v4_bakeoff.sh                          print the commands, run nothing
#
# v3_check             lerp 0.6 (shipped v3) against slerp 0.6, each with its own guidance and with setting B, pick-99, 3 seeds
# ar_flow_base         ARFlowTTS, NorMuon, input noise 0.05
# ar_flow_frontier     the same + Canon layers, 4 residual lanes (mHC), character CTC loss
# mmdit_flow_frontier  MMDiTFlowTTS with the same three
# dual_ar_mimi16       control: the Mimi-16 codec model, NorMuon
#
# All runs: small preset, 20 Alania shards (~71 h), 6,000 steps, then scored on pick (99 sentences, never the held-out 396).
# Checkpoints, logs, results and samples go to Drive experiments/v4_bakeoff. Run it again after a lost session: finished
# parts are skipped and a stopped run continues from its last eval (every 1,000 steps). Features stay on the VM's disk
# and are rebuilt on a new one.
set -uo pipefail

ALL="v3_check ar_flow_base ar_flow_frontier mmdit_flow_frontier dual_ar_mimi16"
D=${DRIVE_DIR:-/content/drive/MyDrive/yz50-demo-day}
OUT=${OUT:-$D/experiments/v4_bakeoff}
CACHE=${CACHE:-/content/cache_v4}
STEPS=${STEPS:-6000}
V3_PRE=${V3_PRE:-$D/experiments/big/big.pt}
V3_FT=${V3_FT:-$D/experiments/voice3d/voice_distill_step00900.pt}
ME_READ=${ME_READ:-$D/tokens/me_read/train_read.npz}
DRY_RUN=${DRY_RUN:-}

die() { echo "error: $*" >&2; exit 2; }

# ---------------------------------------------------------------- what to run (checked before anything is installed)
SKIP_V3='' NAMES=''
for x in "$@"; do
  case "$x" in
    -h|--help) sed -n '2,/^set /p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    --skip_v3) SKIP_V3=1 ;;
    *) case " $ALL " in *" $x "*) NAMES="$NAMES $x" ;; *) die "unknown run '$x', choose from: $ALL" ;; esac ;;
  esac
done
TODO=''
for x in ${NAMES:-$ALL}; do
  [ -n "$SKIP_V3" ] && [ "$x" = v3_check ] && continue
  TODO="$TODO $x"
done
[ -n "$TODO" ] || die 'nothing to run'

cd "$(dirname "$0")/.." || exit 2
echo "to run:$TODO"
if [ -z "$DRY_RUN" ]; then
  [ -d "$D" ] || die "$D not found. Mount Drive first, otherwise the results are lost with the VM."
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || die 'no GPU'
  pip -q install faster-whisper jiwer vocos nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" 2>&1 | tail -1
  mkdir -p "$OUT/v3_check" "$CACHE"
fi

run() {        # run LOGFILE COMMAND...: everything to the log, the interesting lines to the screen, the command's exit code back
  local log=$1; shift
  if [ -n "$DRY_RUN" ]; then printf '%q ' "$@"; echo; return 0; fi
  "$@" 2>&1 | tee -a "$log" | grep --line-buffered -vE 'it/s|%\||Warning|^ *$'
  return "${PIPESTATUS[0]}"
}

# ---------------------------------------------------------------- v3: does slerp or setting B hold up on all 99 sentences?
v3_check() {
  local v=$OUT/v3_check tmp=$CACHE/v3 name
  if [ -z "$DRY_RUN" ]; then
    for f in "$V3_PRE" "$V3_FT"; do [ -f "$f" ] || { echo "missing $f (set V3_PRE / V3_FT)"; return 1; }; done
  fi
  for name in lerp_0.6 slerp_0.6; do
    if grep -qs '"total_s"' "$v/$name.json"; then echo "v3_check $name: done"; continue; fi    # written when all settings are in
    run "$v/console.log" python - "$V3_PRE" "$V3_FT" "$name" "$tmp/$name.pt" <<'PY' || return 1
import sys, torch
sys.path.insert(0, 'exp')
import wsp
pre_path, ft_path, name, out = sys.argv[1:]
pre = torch.load(pre_path, map_location='cpu', weights_only=False, mmap=True)
ft = torch.load(ft_path, map_location='cpu', weights_only=False, mmap=True)['model']
merge = {'lerp': wsp.lerp_merge, 'slerp': wsp.slerp_merge}[name.split('_')[0]]
wsp.save_merged(pre, merge(pre['model'], ft, 0.6), out, dict(recipe=name, alpha=0.6, cfg_scale=1.5, src='exp/run_v4_bakeoff.sh'))
print('merged', name)
PY
    run "$v/console.log" python -u exp/bench.py --ckpt "$tmp/$name.pt" --out "$v/$name.json" --split pick --seeds 0 1 2 \
      --device cuda --utmos download --me_read "$ME_READ" \
      --config "base:cfg_scale=1.5" --config "B:cfg_cb0=2.0,cfg_scale=1.2,min_p=0.05,rep_penalty=1.05" || return 1
  done
  [ -n "$DRY_RUN" ] && return 0
  python - "$v" <<'PY'
import json, sys
sys.path.insert(0, 'exp')
import bench
res = {f'{m} {c}': r for m in ('lerp_0.6', 'slerp_0.6')
       for c, r in json.load(open(f'{sys.argv[1]}/{m}.json', encoding='utf-8'))['results'].items()}
print(bench.table(res))
base = res['lerp_0.6 base']['sentences']
for n, r in list(res.items())[1:]:
    d = bench.wer_delta(r['sentences'], base)
    print(f"{n}: WER {d['wer']:+.2%} vs lerp_0.6 base (shipped v3), 95% interval {d['lo']:+.2%} to {d['hi']:+.2%}")
PY
}

# ---------------------------------------------------------------- the 35M-class runs
finished() {   # is this run in the results file, trained for STEPS steps and scored?
  python3 - "$OUT/results_v4.json" "$1" "$STEPS" <<'PY'
import json, os, sys
path, run, steps = sys.argv[1:]
r = json.load(open(path)).get(run, {}) if os.path.exists(path) else {}
sys.exit(0 if r.get('score') and r['steps'] == int(steps) else 1)
PY
}

train() {      # train RUN MODEL [extra flags]
  local name=$1 model=$2; shift 2
  if finished "$name"; then echo "$name: done"; return 0; fi
  run "$OUT/$name.console.log" python -u exp/lab_v4_codec.py --run "$name" --model "$model" --preset small --alania 1 21 \
    --steps "$STEPS" --split pick --score 99 --opt normuon --samples --cache "$CACHE" --out "$OUT" "$@"
}

FRONTIER="--canon --mhc_lanes 4 --ctc_weight 0.1"
FAILED=''
for x in $TODO; do
  echo "== $x $(date '+%H:%M')"
  case $x in
    v3_check)            v3_check ;;
    ar_flow_base)        train $x ar_flow --input_noise 0.05 ;;
    ar_flow_frontier)    train $x ar_flow --input_noise 0.05 $FRONTIER ;;
    mmdit_flow_frontier) train $x mmdit_flow $FRONTIER ;;     # prompt-consistency inference is generate()'s default
    dual_ar_mimi16)      train $x dual_ar_mimi16 ;;
  esac || { echo "!! $x failed, see its console log in $OUT"; FAILED="$FAILED $x"; }
done

# ---------------------------------------------------------------- summary
[ -n "$DRY_RUN" ] && exit 0
if [ -f "$OUT/results_v4.json" ]; then
  python3 - "$OUT/results_v4.json" <<'PY'
import json, sys
print('\n| run | params | train min | WER (as in RESULTS.md) | CER | UTMOS | RTF |\n|' + ' --- |' * 7)
for n, r in json.load(open(sys.argv[1])).items():
    s = r.get('score')
    if s: print(f"| {n} | {r['params'] / 1e6:.1f}M | {r['minutes']:.0f} | {s['wer']:.1%} | {s['cer']:.1%} | {s['utmos']:.2f} | {s['gen_rtf']:.3f} |")
PY
fi
[ -z "$FAILED" ] || { echo "failed:$FAILED"; exit 1; }
