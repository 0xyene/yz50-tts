#!/bin/bash
# Upload a big local file to a Colab VM in 20 MB pieces (single uploads time out), then join and check it.
#   exp/colab_put.sh SESSION LOCAL_FILE REMOTE_PATH
set -e
S=$1; F=$2; R=$3; C=${COLAB:-$HOME/.local/bin/colab}
if [ $(stat -f%z "$F" 2>/dev/null || stat -c%s "$F") -lt 20000000 ]; then    # small: one upload, no join step on the kernel
  for t in 1 2 3 4 5; do $C upload -s "$S" "$F" "$R" </dev/null 2>&1 | grep -q Uploaded && { echo "ok $R"; exit 0; }; sleep 3; done
  echo "upload failed for $R"; exit 1
fi
T=$(mktemp -d); split -b 20m "$F" "$T/up_"
for p in "$T"/up_*; do
  for t in 1 2 3 4 5; do $C upload -s "$S" "$p" "/content/$(basename "$p")" </dev/null 2>&1 | grep -q Uploaded && break; sleep 3; done
done
want=$(md5 -q "$F" 2>/dev/null || md5sum "$F" | cut -d' ' -f1)
printf '%s\n' "!cd /content && cat up_* > '$R' && rm up_* && md5sum '$R'" | $C exec -s "$S" --timeout 600 2>&1 | grep -q "$want" \
  && echo "ok $R" || { echo "checksum mismatch for $R"; exit 1; }
rm -rf "$T"
