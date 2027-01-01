#!/bin/bash
# Mac side of the GPU queue: one job on its own Colab CLI session, with no browser and no Drive.
#   nohup exp/queue/run_job.sh JOB [GPU] [HOURS] &        JOB: dpo | yodas3 | pretrain | voice | test (CPU dry run)
# 1. a new session (or the one already running for JOB)   2. inputs uploaded, plus earlier results when resuming
# 3. exp/queue/job_JOB.sh started in the kernel; it keeps running when this Mac sleeps or goes offline
# 4. every 5 min: job.log and STATUS pulled to ~/yz50-tts-runs/queue/JOB
# 5. once STATUS is not "running": out.tar pulled and unpacked, then the VM is stopped at once (no idle billing)
# Running it again after a cut-off resumes: the newest results are uploaded and the job skips what is done.
JOB=$1; GPU=${2:-L4}; HOURS=${3:-11}
C=$HOME/.local/bin/colab; H=$(cd "$(dirname "$0")/../.." && pwd); Q=$HOME/yz50-tts-runs/queue; L=$Q/$JOB; S=yz-$JOB
mkdir -p "$L"; cd "$L"
log() { echo "$(date '+%F %T') $*" | tee -a "$L/driver.log"; }
pull() { $C download -s $S "$1" "$2.tmp" </dev/null >/dev/null 2>&1 && mv "$2.tmp" "$2"; }
up() { "$H/exp/colab_put.sh" $S "$1" "$2" 2>&1 | tail -1 | tee -a "$L/driver.log" | grep -q '^ok' || { log "upload failed: $1"; stop_vm; exit 1; }; }
stop_vm() { for t in 1 2 3; do $C stop -s $S </dev/null >/dev/null 2>&1 && { log "VM stopped"; return; }; sleep 10; done; log "COULD NOT STOP VM $S"; }

# 1
if $C sessions 2>/dev/null | grep -q "$S"; then log "session $S already running: watching it"; FRESH=0
else
  log "new $GPU session $S"; $C new -s $S $([ $GPU = CPU ] || echo --gpu $GPU) </dev/null 2>&1 | tail -2 | tee -a "$L/driver.log"
  $C sessions 2>/dev/null | grep -q "$S" || { log "no $GPU available"; exit 2; }; FRESH=1
fi
if [ $FRESH = 1 ]; then
  # 2: inputs per job (built on the Mac), and the newest earlier results
  printf '!mkdir -p /content/in\n' | $C exec -s $S --timeout 60 </dev/null >/dev/null 2>&1 || true
  [ -f "$HOME/.cache/huggingface/token" ] && "$H/exp/colab_put.sh" $S "$HOME/.cache/huggingface/token" /content/hf_token 2>&1 | tail -1 | tee -a "$L/driver.log" || true
  case $JOB in
    pretrain) tar -cf "$Q/yodas3.tar" -C "$Q/yodas3/out" real_yodas3
              up "$HOME/yz50-tts-runs/alania.tar" /content/in/alania.tar; up "$HOME/yz50-tts-runs/nat/big.pt" /content/in/big.pt
              up "$Q/yodas3.tar" /content/in/yodas3.tar ;;
    voice)    up "$Q/pretrain/out/big_nat/big_nat.pt" /content/in/pre.pt; up "$Q/voice.tar" /content/in/voice.tar ;;
    v4_voice)      up "$HOME/yz50-tts-runs/me_raw.tar" /content/me_raw.tar ;;
    v4_stage1_fix) up "$HOME/yz50-tts-runs/v4_data_121h.tar" /content/v4_data_121h.tar ;;
    v4_posttrain)  up "$Q/v4_stage1_fix/out/v4_stage1/ar_vae2_fixed_mix.pt" /content/base.pt
                   up "$HOME/yz50-tts-runs/v4_data_121h.tar" /content/v4_data_121h.tar
                   up "$Q/v4_voice/out/me_real_audiovae2/me_real_0000.npz" /content/me_real_0000.npz
                   up "$HOME/yz50-tts-runs/me_raw.tar" /content/me_raw.tar ;;
    v4_eval)       up "$Q/v4_posttrain/out/posttrain/ar_vae2_stage2_voice_lock.pt" /content/stage2.pt
                   up "$Q/v4_posttrain/out/posttrain/ar_vae2_stage3_short_sft.pt" /content/stage3.pt
                   up "$HOME/yz50-tts-runs/me_raw.tar" /content/me_raw.tar ;;
  esac
  prev=$(ls -t "$L/out.tar" "$L/out_small.tar" 2>/dev/null | head -1)
  [ -n "$prev" ] && { log "resuming from $(basename $prev)"; up "$prev" /content/in_out.tar; }
  # 3 (with WebSocket-drop retry guard: verify /content/STATUS appears within 30s)
  for attempt in 1 2 3; do
    printf '%s\n' '%%bash' "cd /content && rm -rf repo && git clone -q -b v2 https://github.com/0xyene/yz50-tts repo && HOURS=$HOURS bash repo/exp/queue/job_$JOB.sh > /content/job.log 2>&1" \
      | nohup $C exec -s $S --timeout 0 > "$L/exec.out" 2>&1 &
    sleep 25
    pull /content/STATUS "$L/STATUS" && break
    log "exec launch attempt $attempt did not create STATUS — retrying"
  done
  log "job $JOB started (limit ${HOURS} h)"; sleep 95
fi
# 4
miss=0
while true; do
  if pull /content/STATUS "$L/STATUS"; then miss=0; else miss=$((miss + 1)); fi
  pull /content/job.log "$L/job.log"
  st=$(cat "$L/STATUS" 2>/dev/null)
  [ -n "$st" ] && [ "$st" != running ] && break
  if [ $miss -ge 12 ]; then        # an hour without an answer: the VM is gone (or this Mac was offline the whole time)
    $C sessions 2>/dev/null | grep -q "$S" || { log "session $S is gone; results so far: $(ls $L/out_small.tar 2>/dev/null)"; exit 3; }
    miss=0
  fi
  [ $(( $(date +%s) / 300 % 2 )) = 0 ] && pull /content/out_small.tar "$L/out_small.tar"
  sleep 300
done
# 5
log "job ended: $st"
for t in 1 2 3; do "$H/exp/colab_get.sh" $S /content/out.tar "$L/out.tar" >> "$L/driver.log" 2>&1 && break; sleep 60; done
[ -f "$L/out.tar" ] && rm -rf "$L/out" && tar -xf "$L/out.tar" -C "$L" && log "results in $L/out ($(du -sh $L/out | cut -f1))" \
  || log "COULD NOT PULL out.tar; small results: $(ls $L/out_small.tar 2>/dev/null)"
stop_vm
$C usage 2>/dev/null | tail -3 | tee -a "$L/driver.log"
log "DRIVER DONE $st"
