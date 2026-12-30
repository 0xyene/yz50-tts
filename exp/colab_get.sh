#!/bin/bash
# Download a big file from a Colab VM in 20 MB pieces (the kernel must be free), join and check it.
#   exp/colab_get.sh SESSION REMOTE_FILE LOCAL_FILE
S=$1; R=$2; F=$3; C=${COLAB:-$HOME/.local/bin/colab}; T=$(mktemp -d)
out=$(printf '%s\n' "!cd /content && rm -rf dl_parts && mkdir dl_parts && split -b 20m '$R' dl_parts/p_ && ls dl_parts && md5sum '$R'" \
      | $C exec -s "$S" --timeout 1800 2>&1)
want=$(echo "$out" | grep -E '^[0-9a-f]{32} ' | cut -d' ' -f1); parts=$(echo "$out" | grep -oE '\bp_[a-z]+\b' | sort -u)
[ -n "$want" ] && [ -n "$parts" ] || { echo "could not split $R: $out" | tail -3; exit 1; }
for p in $parts; do
  for t in 1 2 3 4 5 6; do $C download -s "$S" "/content/dl_parts/$p" "$T/$p" </dev/null >/dev/null 2>&1 && [ -s "$T/$p" ] && break; sleep 5; done
  [ -s "$T/$p" ] || { echo "download failed: $p"; exit 1; }
done
cat $(for p in $parts; do echo "$T/$p"; done) > "$F.part"
got=$(md5 -q "$F.part" 2>/dev/null || md5sum "$F.part" | cut -d' ' -f1)
[ "$got" = "$want" ] && mv "$F.part" "$F" && rm -rf "$T" && echo "ok $F" || { echo "checksum mismatch for $F"; exit 1; }
