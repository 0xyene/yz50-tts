# Sourced by every job_*.sh on the VM. Results live in /content/out; the Mac driver (run_job.sh) pulls them.
#   /content/in/out.tar   results of an earlier, cut-off run of the same job (uploaded by the driver): unpacked first
#   /content/STATUS       running | done | failed | timeout   (the driver stops the VM once it is not "running")
#   /content/out_small.tar  everything but *.pt, refreshed every 10 min, so a lost VM loses at most 10 min of small files
set -o pipefail
O=/content/out; mkdir -p $O /content/in
for tokf in /content/hf_token /content/in/hf_token; do
  if [ -f "$tokf" ]; then
    mkdir -p /root/.cache/huggingface
    cp "$tokf" /root/.cache/huggingface/token
    chmod 600 /root/.cache/huggingface/token
    export HF_TOKEN="$(cat "$tokf" | tr -d '\r\n')"
    break
  fi
done
for prevtar in /content/in_out.tar /content/in/out.tar; do
  [ -f "$prevtar" ] && tar -xf "$prevtar" -C /content && echo "resumed from earlier results: $(du -sh $O | cut -f1)" && break
done
echo running > /content/STATUS
( while sleep 600; do tar --exclude='*.pt' -cf /content/out_small.tar.tmp -C /content out 2>/dev/null && mv /content/out_small.tar.tmp /content/out_small.tar; done ) &
SMALL=$!
finish() {   # finish STATUS: pack everything, then flip the status (the driver waits for the flip)
  kill $SMALL 2>/dev/null; tar -cf /content/out.tar -C /content out; echo "JOB $1 $(du -sh /content/out.tar | cut -f1)"; echo "$1" > /content/STATUS
}
run() {      # run HOURS CMD...: CMD with a time limit; returns done / timeout / failed in $R
  timeout ${1}h "${@:2}"; local e=$?
  if [ $e = 0 ]; then R=done; elif [ $e = 124 ]; then R=timeout; else R=failed; fi
}
cd /content/repo; git log --oneline -1
pip -q install faster-whisper jiwer librosa nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*" 2>&1 | tail -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
