"""Encode real Alperen recordings (me_raw) to AudioVAE2 (25Hz x 64) .npz shard (speaker=6, leak-checked)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, 'exp')):
    if p not in sys.path:
        sys.path.insert(0, p)

import lab
from exp.audiovae2 import AudioVAE2
from pipeline.core import SR, resample
from pipeline.distill_v2 import build_leak_check, load_me_raw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--me', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    done_flag = os.path.join(a.out, 'me_real.complete')
    if os.path.exists(done_flag):
        print(f'[encode_me_real] already done: {done_flag}')
        return 0

    clips, val = load_me_raw(a.me)
    leak = build_leak_check(val_texts=val)
    vae = AudioVAE2.from_pretrained(a.device)

    wavs, texts, spks = [], [], []
    n_leak = 0
    for cid, text, wav, sr in clips:
        ids = lab.encode_text(text)
        if not ids:
            continue
        if leak.hit(text):
            n_leak += 1
            continue
        y = resample(wav.astype(np.float32), sr, SR)
        if len(y) < SR // 4 or len(y) > 25 * SR:
            continue
        wavs.append(y)
        texts.append(np.array(ids, dtype=np.int16))
        spks.append(lab.ME)

    if not wavs:
        raise SystemExit(f'[encode_me_real] no valid clips found in {a.me}')

    feats = []
    for i in range(0, len(wavs), 16):
        feats.extend([z.cpu().numpy().astype(np.float16) for z in vae.encode_batch(wavs[i:i + 16], SR)])

    out_p = os.path.join(a.out, 'me_real_0000.npz')
    tmp_p = out_p[:-4] + '.part.npz'
    np.savez(
        tmp_p,
        feat=np.concatenate(feats),
        lens=np.array([len(f) for f in feats], dtype=np.int32),
        text=np.concatenate(texts).astype(np.int16),
        text_lens=np.array([len(t) for t in texts], dtype=np.int32),
        speaker=np.array(spks, dtype=np.int8),
    )
    os.replace(tmp_p, out_p)
    hours = sum(len(f) for f in feats) / 25.0 / 3600.0
    info = dict(clips=len(feats), hours=round(hours, 4), leak_dropped=n_leak, val_held_out=len(val))
    open(done_flag, 'w', encoding='utf-8').write(json.dumps(info))
    print(f'[encode_me_real] {len(feats)} clips ({hours * 60:.1f} min), {n_leak} leak-dropped, {len(val)} val held out -> {out_p}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
