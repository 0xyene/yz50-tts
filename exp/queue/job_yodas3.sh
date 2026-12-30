#!/bin/bash
# Queue step 2: YODAS3 real Turkish speech (clean tier) to Mimi tokens, resumable: finished recordings are skipped.
source /content/repo/exp/queue/common.sh
pip -q install pandas pyarrow 2>&1 | tail -1
run ${HOURS:-11} python -u -m pipeline.scrape --source yodas3 --tier clean --out $O/real_yodas3
finish $R
