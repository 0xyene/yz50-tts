#!/bin/bash
# Queue step 1: anchored DPO on shipped v3 (pairs, 150 steps, checkpoints every 25, naturalness + WER for each). ~1.5 h L4.
source /content/repo/exp/queue/common.sh
run 6 env E=$O/posttrain bash exp/run_posttrain_nodrive.sh
grep -q "ALL DONE" /content/job.log 2>/dev/null || [ $R != done ] || R=failed
finish $R
