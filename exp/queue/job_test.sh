#!/bin/bash
# Dry run of the queue plumbing on a CPU session: resume, small pulls, status, the big pull. About 4 minutes.
set -o pipefail; O=/content/out; mkdir -p $O /content/in
[ -f /content/in/out.tar ] && tar -xf /content/in/out.tar -C /content && echo resumed
echo running > /content/STATUS; cd /content/repo; git log --oneline -1
head -c 45000000 /dev/urandom > $O/big.bin; date > $O/stamp.txt
tar --exclude='*.bin' -cf /content/out_small.tar -C /content out
sleep 700
tar -cf /content/out.tar -C /content out; echo "JOB done"; echo done > /content/STATUS
