#!/bin/bash
# Upload a big local file to a Colab VM in 20 MB pieces (single uploads time out), then join and check it.
# Every upload attempt has a hard 120s socket timeout so a dropped Wi-Fi connection can NEVER hang an idle GPU VM.
#   exp/colab_put.sh SESSION LOCAL_FILE REMOTE_PATH
set -e
S=$1; F=$2; R=$3; C=${COLAB:-$HOME/.local/bin/colab}
upload_once() {
  python3 -c '
import subprocess, sys
try:
    r = subprocess.run([sys.argv[1], "upload", "-s", sys.argv[2], sys.argv[3], sys.argv[4]],
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=120)
    sys.stdout.write(r.stdout)
    sys.exit(0 if "Uploaded" in r.stdout else 1)
except subprocess.TimeoutExpired:
    sys.stderr.write(f"upload timed out after 120s: {sys.argv[3]}\n")
    sys.exit(124)
' "$C" "$S" "$1" "$2"
}
if [ $(stat -f%z "$F" 2>/dev/null || stat -c%s "$F") -lt 20000000 ]; then    # small: one upload, no join step on the kernel
  for t in 1 2 3 4 5; do upload_once "$F" "$R" >/dev/null 2>&1 && { echo "ok $R"; exit 0; }; sleep 3; done
  echo "upload failed for $R"; exit 1
fi
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
split -b 20m "$F" "$T/up_"
for p in "$T"/up_*; do
  ok=0
  for t in 1 2 3 4 5; do upload_once "$p" "/content/$(basename "$p")" >/dev/null 2>&1 && { ok=1; break; }; sleep 3; done
  [ $ok = 1 ] || { echo "upload failed for $p ($R)"; exit 1; }
done
want=$(md5 -q "$F" 2>/dev/null || md5sum "$F" | cut -d' ' -f1)
printf '%s\n' "!cd /content && cat up_* > '$R' && rm up_* && md5sum '$R'" | $C exec -s "$S" --timeout 600 2>&1 | grep -q "$want" \
  && echo "ok $R" || { echo "checksum mismatch for $R"; exit 1; }
