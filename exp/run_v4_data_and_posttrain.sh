#!/usr/bin/env bash
# Turnkey Colab Data Engine v2, Alperen Voice Distillation v2, and 4-Stage Post-Training Orchestrator (yz50-tts v4).
#
# GPU SIZING RULE (GEMINI.md, measured 2026-12-28):
#   - Use NVIDIA L4 (24 GB, 2.73 units/hr) for ALL stages below (data prep, AudioVAE2 caching,
#     VoxCPM2 LoRA, distillation v2, MMS short-utterance mining, and Stages 1-4 post-training).
#   - NEVER use A100-80GB (13.10 units/hr, 4.8x cost) for these jobs; reserve A100 strictly for 280M+ Stage-2 pretrain.
#   - Colab Pro (subTier=1) disconnects ~30-40 min after laptop sleep: keep Mac plugged in + `caffeinate -dimsu`.
#
# Usage:
#   DRY_RUN=1 bash exp/run_v4_data_and_posttrain.sh data_cache voxcpm_lora distill_v2 mine_short
#   DRY_RUN=1 bash exp/run_v4_data_and_posttrain.sh anneal voice_lock short_sft rft nft dpo
#   AUTO_UNASSIGN=1 BASE_CKPT=/content/drive/MyDrive/yz50-demo-day/experiments/v4_stage2/base.pt \
#     bash exp/run_v4_data_and_posttrain.sh anneal voice_lock short_sft
#
# Stages:
#   data_cache   Build resumable 60/40 AudioVAE2/Mel feature shards on Drive (pipeline/sources_v2.py)
#   voxcpm_lora  Prepare & launch rank-32 VoxCPM2 LoRA on Alperen's real clips (pipeline/distill_v2.py --prep_lora)
#   distill_v2   Naturalness-first Best-of-K distillation w/ ö-start, timbre_z & pause gates (pipeline/distill_v2.py)
#   mine_short   MMS forced-alignment 1-3 word short-utterance miner (pipeline/short_utterances.py)
#   anneal       Post-Train Stage 1: clean expressive mid-training / annealing (exp/posttrain_v4.py --stage anneal)
#   voice_lock   Post-Train Stage 2: EMA + 45% replay + velocity-preservation SFT (exp/posttrain_v4.py --stage voice_lock)
#   short_sft    Post-Train Stage 3: 50/50 MMS short-utterance SFT (exp/posttrain_v4.py --stage short_sft)
#   rft          Post-Train Stage 4A: naturalness-first Best-of-N RFT (exp/posttrain_v4.py --stage rft)
#   nft          Post-Train Stage 4B: DiffusionNFT direct velocity preference FT (exp/posttrain_v4.py --stage nft)
#   dpo          Post-Train Stage 4B: Flow-DPO shared-(t,eps) preference FT (exp/posttrain_v4.py --stage dpo)
set -uo pipefail

ALL_STAGES="data_cache voxcpm_lora distill_v2 mine_short anneal voice_lock short_sft rft nft dpo"

# ---------------------------------------------------------------- Paths & knobs
D="${DRIVE_DIR:-/content/drive/MyDrive/yz50-demo-day}"
CACHE="${CACHE:-$D/cache_v4_audiovae2}"
LEAK_CACHE="${LEAK_CACHE:-$D/cache_leak_eval}"
OUT="${OUT:-$D/experiments/v4_posttrain}"
FEAT="${FEAT:-audiovae2}"
FMT="${FMT:-npz}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-1337}"
SPEAKER_ID="${SPEAKER_ID:-6}"  # src/common.py: ME=6 (PAD=0,BOS=1,SEP=2,EOS=3,MALE=4,FEMALE=5,ME=6)

# Data Engine v2 (60% synthetic Alania + 40% filtered real expressive)
ALANIA_SHARDS_START="${ALANIA_SHARDS_START:-1}"
ALANIA_SHARDS_END="${ALANIA_SHARDS_END:-26}"
ALANIA_HOURS="${ALANIA_HOURS:-90}"
CAPTIONS_HOURS="${CAPTIONS_HOURS:-27}"
FREYA_YODAS_HOURS="${FREYA_YODAS_HOURS:-15}"
EMOTIONAL_HOURS="${EMOTIONAL_HOURS:-7.5}"
OMNIVOICE_HOURS="${OMNIVOICE_HOURS:-10}"
TSC_HOURS="${TSC_HOURS:-6}"
ANTALIA_HOURS="${ANTALIA_HOURS:-4.5}"
EDGE_PAD_MS="${EDGE_PAD_MS:-80}"
MIN_SNR="${MIN_SNR:-15}"
TTS_THRESHOLD="${TTS_THRESHOLD:-0.5}"

# Voice Distillation v2 & MMS Short-Utterance Mining
ME_RAW="${ME_RAW:-$D/data/me_raw}"
ME_CONV="${ME_CONV:-}"
VOXCPM2_DIR="${VOXCPM2_DIR:-openbmb/VoxCPM2}"
LORA_DIR="${LORA_DIR:-$D/experiments/alperen_lora}"
LORA_CKPT="${LORA_CKPT:-$LORA_DIR/ckpt}"
LORA_STEPS="${LORA_STEPS:-}"
DISTILL_OUT="${DISTILL_OUT:-$D/data/me_distill_v2}"
DISTILL_N="${DISTILL_N:-1200}"
DISTILL_K="${DISTILL_K:-3}"
OUT_SR="${OUT_SR:-48000}"
WHISPER_MODEL="${WHISPER_MODEL:-large-v3-turbo}"
USE_UTMOS="${USE_UTMOS:-0}"
MAX_WER="${MAX_WER:-0.06}"
MAX_CER="${MAX_CER:-0.03}"
MAX_START_CER="${MAX_START_CER:-0.15}"
MAX_TIMBRE_Z="${MAX_TIMBRE_Z:-1.35}"
MIN_CPS="${MIN_CPS:-14.0}"
MAX_CPS="${MAX_CPS:-19.8}"
SHORT_OUT="${SHORT_OUT:-$D/data/me_short_mms}"

# Post-Training Checkpoints & Hyperparameters
BASE_CKPT="${BASE_CKPT:-$D/experiments/v4_stage2/base.pt}"
ANNEAL_CKPT="${ANNEAL_CKPT:-$OUT/anneal/stage1_anneal.pt}"
VOICE_LOCK_CKPT="${VOICE_LOCK_CKPT:-$OUT/voice_lock/stage2_voice_lock.pt}"
SHORT_SFT_CKPT="${SHORT_SFT_CKPT:-$OUT/short_sft/stage3_short_sft.pt}"
RFT_CKPT="${RFT_CKPT:-$OUT/rft/stage4_rft.pt}"
ROLLOUT_MANIFEST="${ROLLOUT_MANIFEST:-$OUT/rollouts.jsonl}"
PREF_MANIFEST="${PREF_MANIFEST:-$OUT/preferences.jsonl}"
REPLAY_DATA="${REPLAY_DATA:-$CACHE/alania_synth}"
EXPRESSIVE_DATA="${EXPRESSIVE_DATA:-$CACHE/antalia_voice $CACHE/alania_captions $CACHE/emotional_tr $CACHE/omnivoice_tr}"
TARGET_VOICE_DATA="${TARGET_VOICE_DATA:-$DISTILL_OUT/audiovae2}"
VAL_DATA="${VAL_DATA:-}"
USE_LORA="${USE_LORA:-0}"
LORA_R="${LORA_R:-32}"
BATCH_SIZE="${BATCH_SIZE:-8}"
EMA_DECAY="${EMA_DECAY:-0.995}"

ANNEAL_STEPS="${ANNEAL_STEPS:-1500}"
ANNEAL_LR="${ANNEAL_LR:-1e-4}"
VOICE_LOCK_STEPS="${VOICE_LOCK_STEPS:-1000}"
VOICE_LOCK_LR="${VOICE_LOCK_LR:-5e-5}"
VOICE_LOCK_REPLAY_FRAC="${VOICE_LOCK_REPLAY_FRAC:-0.45}"
VOICE_LOCK_W_VEL="${VOICE_LOCK_W_VEL:-0.5}"
SHORT_SFT_STEPS="${SHORT_SFT_STEPS:-750}"
SHORT_SFT_LR="${SHORT_SFT_LR:-5e-5}"
RFT_STEPS="${RFT_STEPS:-600}"
RFT_LR="${RFT_LR:-3e-5}"
NFT_STEPS="${NFT_STEPS:-400}"
NFT_LR="${NFT_LR:-2e-5}"
NFT_BETA="${NFT_BETA:-1.0}"
NFT_KL_WEIGHT="${NFT_KL_WEIGHT:-0.05}"
DPO_STEPS="${DPO_STEPS:-400}"
DPO_LR="${DPO_LR:-2e-5}"
DPO_BETA="${DPO_BETA:-0.5}"
DPO_STOP_WEIGHT="${DPO_STOP_WEIGHT:-0.1}"

DRY_RUN="${DRY_RUN:-}"
AUTO_UNASSIGN="${AUTO_UNASSIGN:-0}"
MOCK_GPU_NAME="${MOCK_GPU_NAME:-}"

die() { echo "error: $*" >&2; exit 2; }

# ---------------------------------------------------------------- Arg validation
TODO=""
for x in "$@"; do
  case "$x" in
    -h|--help) sed -n '2,/^set /p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *)
      case " $ALL_STAGES " in
        *" $x "*) TODO="$TODO $x" ;;
        *) die "unknown stage '$x', choose from: $ALL_STAGES" ;;
      esac
      ;;
  esac
done
TODO="${TODO:- $ALL_STAGES}"

cd "$(dirname "$0")/.." || exit 2
export PYTHONPATH="${PWD}${PYTHONPATH:+:$PYTHONPATH}"

# ---------------------------------------------------------------- GPU sizing guard (GEMINI.md)
check_gpu_sizing() {
  local gpu_info="$MOCK_GPU_NAME"
  if [ -z "$gpu_info" ] && [ -z "$DRY_RUN" ]; then
    gpu_info="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true)"
    [ -n "$gpu_info" ] || die "no GPU detected by nvidia-smi (pass DEVICE=cpu or DRY_RUN=1 for offline dry run)"
  fi
  if [ -n "$gpu_info" ]; then
    echo "[gpu] detected: $gpu_info"
    case "$gpu_info" in
      *A100*|*a100*|*H100*|*h100*)
        echo "WARNING [GEMINI.md GPU Sizing Rule]: You are running data/distill/post-training stages on $gpu_info!" >&2
        echo "WARNING: A100-80GB costs 13.10 units/hr vs L4 2.73 units/hr (4.8x cost for ~1.7x speed = ~2.6x worse units/run)." >&2
        echo "WARNING: Switch Colab runtime to L4 (24 GB) and terminate this A100 under 'Manage sessions' unless training 280M+ Stage-2!" >&2
        ;;
    esac
  fi
}

# ---------------------------------------------------------------- Optional Colab auto-unassign
cleanup_on_exit() {
  local rc=$?
  if [ "$AUTO_UNASSIGN" = "1" ]; then
    if [ -n "$DRY_RUN" ]; then
      echo "[dry-run] exit hook: python3 -c \"from google.colab import runtime; runtime.unassign()\""
    else
      echo "[colab] AUTO_UNASSIGN=1 -> calling google.colab.runtime.unassign() (exit code $rc)"
      python3 -c "from google.colab import runtime; runtime.unassign()" 2>/dev/null || true
    fi
  fi
  exit "$rc"
}
trap cleanup_on_exit EXIT

echo "== yz50-tts v4 Data & Post-Training Orchestrator =="
echo "stages:$TODO | feat=$FEAT | device=$DEVICE | drive=$D"
check_gpu_sizing

if [ -z "$DRY_RUN" ]; then
  [ -d "$D" ] || die "$D not found. Mount Google Drive first so caches and checkpoints survive VM disconnects!"
  mkdir -p "$CACHE" "$LEAK_CACHE" "$OUT"
fi

run() {
  local log=$1; shift
  if [ -n "$DRY_RUN" ]; then
    printf '%q ' "$@"
    echo
    return 0
  fi
  mkdir -p "$(dirname "$log")"
  "$@" 2>&1 | tee -a "$log" | grep --line-buffered -vE 'it/s|%\||Warning|^ *$'
  return "${PIPESTATUS[0]}"
}

# ---------------------------------------------------------------- Stage handlers
stage_data_cache() {
  local log="$OUT/data_cache.console.log"
  run "$log" python3 -u -m pipeline.sources_v2 --source alania_synth --out "$CACHE/alania_synth" \
    --feat "$FEAT" --fmt "$FMT" --shards "$ALANIA_SHARDS_START" "$ALANIA_SHARDS_END" \
    --hours "$ALANIA_HOURS" --edge_pad_ms "$EDGE_PAD_MS" --min_snr "$MIN_SNR" \
    --cache_dir "$LEAK_CACHE" --device "$DEVICE" || return $?
  run "$log" python3 -u -m pipeline.sources_v2 --source alania_captions --out "$CACHE/alania_captions" \
    --feat "$FEAT" --fmt "$FMT" --hours "$CAPTIONS_HOURS" --edge_pad_ms "$EDGE_PAD_MS" \
    --min_snr "$MIN_SNR" --min_bw 16000 --tts_threshold "$TTS_THRESHOLD" \
    --cache_dir "$LEAK_CACHE" --device "$DEVICE" || return $?
  run "$log" python3 -u -m pipeline.sources_v2 --source freya_yodas --out "$CACHE/freya_yodas" \
    --feat "$FEAT" --fmt "$FMT" --hours "$FREYA_YODAS_HOURS" --edge_pad_ms "$EDGE_PAD_MS" \
    --min_snr "$MIN_SNR" --tts_threshold "$TTS_THRESHOLD" \
    --cache_dir "$LEAK_CACHE" --device "$DEVICE" || return $?
  run "$log" python3 -u -m pipeline.sources_v2 --source emotional_tr --out "$CACHE/emotional_tr" \
    --feat "$FEAT" --fmt "$FMT" --hours "$EMOTIONAL_HOURS" --edge_pad_ms "$EDGE_PAD_MS" \
    --min_snr "$MIN_SNR" --cache_dir "$LEAK_CACHE" --device "$DEVICE" || return $?
  run "$log" python3 -u -m pipeline.sources_v2 --source omnivoice_tr --out "$CACHE/omnivoice_tr" \
    --feat "$FEAT" --fmt "$FMT" --hours "$OMNIVOICE_HOURS" --edge_pad_ms "$EDGE_PAD_MS" \
    --min_snr "$MIN_SNR" --cache_dir "$LEAK_CACHE" --device "$DEVICE" || return $?
  run "$log" python3 -u -m pipeline.sources_v2 --source tsc_clean --out "$CACHE/tsc_clean" \
    --feat "$FEAT" --fmt "$FMT" --hours "$TSC_HOURS" --edge_pad_ms "$EDGE_PAD_MS" \
    --min_snr "$MIN_SNR" --cache_dir "$LEAK_CACHE" --device "$DEVICE" || return $?
  run "$log" python3 -u -m pipeline.sources_v2 --source antalia_voice --out "$CACHE/antalia_voice" \
    --feat "$FEAT" --fmt "$FMT" --hours "$ANTALIA_HOURS" --edge_pad_ms "$EDGE_PAD_MS" \
    --min_snr "$MIN_SNR" --cache_dir "$LEAK_CACHE" --device "$DEVICE" || return $?
}

stage_voxcpm_lora() {
  local log="$OUT/voxcpm_lora.console.log"
  local cmd=(python3 -u pipeline/distill_v2.py --me "$ME_RAW" --out "$LORA_DIR" --out_sr "$OUT_SR" --prep_lora "$VOXCPM2_DIR")
  [ -n "$ME_CONV" ] && cmd+=(--conv_me "$ME_CONV")
  [ -n "$LORA_STEPS" ] && cmd+=(--lora_steps "$LORA_STEPS")
  run "$log" "${cmd[@]}" || return $?
  run "$log" bash "$LORA_DIR/run_lora_colab.sh"
}

stage_distill_v2() {
  local log="$OUT/distill_v2.console.log"
  local cmd=(
    python3 -u pipeline/distill_v2.py
    --me "$ME_RAW"
    --out "$DISTILL_OUT"
    --n "$DISTILL_N"
    --k "$DISTILL_K"
    --teacher voxcpm2
    --out_sr "$OUT_SR"
    --max_wer "$MAX_WER"
    --max_cer "$MAX_CER"
    --max_start_cer "$MAX_START_CER"
    --max_timbre_z "$MAX_TIMBRE_Z"
    --min_cps "$MIN_CPS"
    --max_cps "$MAX_CPS"
    --whisper "$WHISPER_MODEL"
    --cache_audiovae2
    --seed "$SEED"
  )
  [ -n "$ME_CONV" ] && cmd+=(--conv_me "$ME_CONV")
  [ -n "$LORA_CKPT" ] && cmd+=(--lora "$LORA_CKPT")
  [ "$USE_UTMOS" = "1" ] && cmd+=(--utmos)
  if [ -z "$DRY_RUN" ] && [ -d "$DISTILL_OUT" ]; then
    cmd+=(--after "$DISTILL_OUT")
  fi
  run "$log" "${cmd[@]}"
}

stage_mine_short() {
  local log="$OUT/mine_short.console.log"
  local in_dirs=("$ME_RAW" "$DISTILL_OUT")
  [ -n "$ME_CONV" ] && in_dirs+=("$ME_CONV")
  run "$log" python3 -u pipeline/short_utterances.py \
    --in_dir "${in_dirs[@]}" \
    --out "$SHORT_OUT" \
    --min_words 1 --max_words 3 \
    --min_dur 0.35 --max_dur 1.6 \
    --pad_ms 60 --min_score 0.45 --max_per_phrase 5 \
    --speaker "$SPEAKER_ID" --device "$DEVICE" --cache_audiovae2
}

stage_anneal() {
  local log="$OUT/anneal.console.log"
  # shellcheck disable=SC2206
  local exp_arr=($EXPRESSIVE_DATA)
  local cmd=(
    python3 -u exp/posttrain_v4.py
    --stage anneal
    --ckpt "$BASE_CKPT"
    --out "$OUT/anneal"
    --run stage1_anneal
    --target_data "${exp_arr[@]}"
    --speaker "$SPEAKER_ID"
    --steps "$ANNEAL_STEPS"
    --batch_size "$BATCH_SIZE"
    --lr "$ANNEAL_LR"
    --schedule cosine
    --ema "$EMA_DECAY"
    --eval_every 200 --save_every 500
    --seed "$SEED" --device "$DEVICE" --resume
  )
  if [ -n "$VAL_DATA" ]; then
    # shellcheck disable=SC2206
    local val_arr=($VAL_DATA)
    cmd+=(--val_data "${val_arr[@]}")
  fi
  run "$log" "${cmd[@]}"
}

stage_voice_lock() {
  local log="$OUT/voice_lock.console.log"
  # shellcheck disable=SC2206
  local tgt_arr=($TARGET_VOICE_DATA)
  # shellcheck disable=SC2206
  local rep_arr=($REPLAY_DATA)
  local cmd=(
    python3 -u exp/posttrain_v4.py
    --stage voice_lock
    --ckpt "$ANNEAL_CKPT"
    --out "$OUT/voice_lock"
    --run stage2_voice_lock
    --target_data "${tgt_arr[@]}"
    --replay_data "${rep_arr[@]}"
    --speaker "$SPEAKER_ID"
    --replay_frac "$VOICE_LOCK_REPLAY_FRAC"
    --w_vel "$VOICE_LOCK_W_VEL"
    --steps "$VOICE_LOCK_STEPS"
    --batch_size "$BATCH_SIZE"
    --lr "$VOICE_LOCK_LR"
    --schedule cosine
    --ema "$EMA_DECAY"
    --eval_every 100 --save_every 250
    --patience 3 --max_val_regression 0.15
    --seed "$SEED" --device "$DEVICE" --resume
  )
  [ "$USE_LORA" = "1" ] && cmd+=(--lora --lora_r "$LORA_R")
  if [ -n "$VAL_DATA" ]; then
    # shellcheck disable=SC2206
    local val_arr=($VAL_DATA)
    cmd+=(--val_data "${val_arr[@]}")
  fi
  run "$log" "${cmd[@]}"
}

stage_short_sft() {
  local log="$OUT/short_sft.console.log"
  # shellcheck disable=SC2206
  local rep_arr=($TARGET_VOICE_DATA)
  local cmd=(
    python3 -u exp/posttrain_v4.py
    --stage short_sft
    --ckpt "$VOICE_LOCK_CKPT"
    --out "$OUT/short_sft"
    --run stage3_short_sft
    --target_data "$SHORT_OUT/audiovae2"
    --replay_data "${rep_arr[@]}"
    --speaker "$SPEAKER_ID"
    --max_short_seconds 1.6
    --replay_frac 0.50
    --w_vel 0.25
    --steps "$SHORT_SFT_STEPS"
    --batch_size "$BATCH_SIZE"
    --lr "$SHORT_SFT_LR"
    --schedule cosine
    --ema "$EMA_DECAY"
    --eval_every 100 --save_every 250
    --patience 3 --max_val_regression 0.15
    --seed "$SEED" --device "$DEVICE" --resume
  )
  run "$log" "${cmd[@]}"
}

stage_rft() {
  local log="$OUT/rft.console.log"
  # shellcheck disable=SC2206
  local rep_arr=($REPLAY_DATA)
  run "$log" python3 -u exp/posttrain_v4.py \
    --stage rft \
    --ckpt "$SHORT_SFT_CKPT" \
    --out "$OUT/rft" \
    --run stage4_rft \
    --rollout_manifest "$ROLLOUT_MANIFEST" \
    --replay_data "${rep_arr[@]}" \
    --speaker "$SPEAKER_ID" \
    --min_margin 0.25 \
    --replay_frac 0.45 \
    --w_vel 0.5 \
    --steps "$RFT_STEPS" \
    --batch_size "$BATCH_SIZE" \
    --lr "$RFT_LR" \
    --schedule cosine \
    --ema "$EMA_DECAY" \
    --eval_every 100 --save_every 200 \
    --patience 3 --max_val_regression 0.15 \
    --seed "$SEED" --device "$DEVICE" --resume
}

stage_nft() {
  local log="$OUT/nft.console.log"
  # shellcheck disable=SC2206
  local rep_arr=($REPLAY_DATA)
  local cmd=(
    python3 -u exp/posttrain_v4.py
    --stage nft
    --ckpt "$RFT_CKPT"
    --out "$OUT/nft"
    --run stage4_nft
    --pref_manifest "$PREF_MANIFEST"
    --replay_data "${rep_arr[@]}"
    --speaker "$SPEAKER_ID"
    --beta "$NFT_BETA"
    --kl_weight "$NFT_KL_WEIGHT"
    --w_vel 0.25
    --steps "$NFT_STEPS"
    --batch_size 4
    --lr "$NFT_LR"
    --schedule cosine
    --ema "$EMA_DECAY"
    --eval_every 50 --save_every 200
    --patience 3 --max_val_regression 0.25
    --seed "$SEED" --device "$DEVICE" --resume
  )
  [ "$USE_LORA" = "1" ] && cmd+=(--lora --lora_r "$LORA_R")
  run "$log" "${cmd[@]}"
}

stage_dpo() {
  local log="$OUT/dpo.console.log"
  # shellcheck disable=SC2206
  local rep_arr=($REPLAY_DATA)
  local cmd=(
    python3 -u exp/posttrain_v4.py
    --stage dpo
    --ckpt "$RFT_CKPT"
    --out "$OUT/dpo"
    --run stage4_dpo
    --pref_manifest "$PREF_MANIFEST"
    --replay_data "${rep_arr[@]}"
    --speaker "$SPEAKER_ID"
    --beta "$DPO_BETA"
    --stop_dpo_weight "$DPO_STOP_WEIGHT"
    --w_vel 0.25
    --steps "$DPO_STEPS"
    --batch_size 4
    --lr "$DPO_LR"
    --schedule cosine
    --ema "$EMA_DECAY"
    --eval_every 50 --save_every 200
    --patience 3 --max_val_regression 0.25
    --seed "$SEED" --device "$DEVICE" --resume
  )
  [ "$USE_LORA" = "1" ] && cmd+=(--lora --lora_r "$LORA_R")
  run "$log" "${cmd[@]}"
}

# ---------------------------------------------------------------- Dispatch
FAILED=""
for st in $TODO; do
  echo "== stage: $st ($(date '+%H:%M:%S'))"
  "stage_$st" || { echo "!! stage $st failed" >&2; FAILED="$FAILED $st"; }
done

[ -z "$FAILED" ] || { echo "failed stages:$FAILED" >&2; exit 1; }
echo "== all requested stages completed cleanly =="
