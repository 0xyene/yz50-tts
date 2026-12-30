#!/bin/bash
# Queue step 3: continue pretraining big.pt on Alania + about 130 h of YODAS3 real speech (variant big_nat in exp/lab.py).
# Inputs from the driver: /content/in/alania.tar (tokens/alania), /content/in/big.pt, /content/in/yodas3.tar (real_yodas3).
source /content/repo/exp/queue/common.sh
mkdir -p /content/data && cd /content/data
[ -d alania ] || tar -xf /content/in/alania.tar; [ -d real_yodas3 ] || tar -xf /content/in/yodas3.tar
mkdir -p mix; ln -sf /content/data/alania/val.npz mix/val.npz
for f in alania/train_*.npz; do ln -sf /content/data/$f mix/train_a_$(basename $f .npz | sed s/train_//).npz; done
python - <<'PY'     # the share of real speech: about 130 h, chosen whole files, same order every time
import glob, json, os
fs = sorted(glob.glob('/content/data/real_yodas3/train_*.npz')); hours, keep = 0.0, []
for f in fs:
    if hours >= 130: break
    hours += sum(json.loads(l)['seconds'] for l in open(f.replace('.npz', '.jsonl'))) / 3600; keep.append(f)
for f in keep: os.symlink(f, '/content/data/mix/train_y_' + os.path.basename(f)[6:]) if not os.path.exists('/content/data/mix/train_y_' + os.path.basename(f)[6:]) else None
print(f'real speech share: {len(keep)} of {len(fs)} files, {hours:.0f} h')
PY
cd /content/repo
run ${HOURS:-11} python -u exp/lab.py --variant big_nat --data /content/data/mix --out $O/big_nat
finish $R
