"""Split AudioVAE2 .npz shards strictly into male ({2, 4}) and female ({5, 7}) shard dirs (zero cross-gender bleed)."""
from __future__ import annotations

import argparse
import glob
import os
import numpy as np


def split_shards(src_dirs: list[str], male_out: str, female_out: str, remap_real: bool = True) -> None:
    os.makedirs(male_out, exist_ok=True)
    os.makedirs(female_out, exist_ok=True)
    m_idx = f_idx = 0
    m_clips = f_clips = 0

    for sd in src_dirs:
        is_real = os.path.basename(os.path.normpath(sd)) == 'real'
        for p in sorted(glob.glob(os.path.join(sd, '*.npz'))):
            if p.endswith('.part.npz'):
                continue
            with np.load(p) as z:
                feat = z['feat']
                lens = z['lens'].astype(np.int32)
                text = z['text'].astype(np.int16)
                tlens = z['text_lens'].astype(np.int32)
                spks = z['speaker'].astype(np.int8).copy()
                if remap_real and is_real:
                    spks = np.where(spks == 4, 2, np.where(spks == 5, 7, spks)).astype(np.int8)

                f_off = np.concatenate([[0], np.cumsum(lens)])
                t_off = np.concatenate([[0], np.cumsum(tlens)])

                for label, keep_set, out_dir in (('male', {2, 4}, male_out), ('female', {5, 7}, female_out)):
                    sel = [i for i, s in enumerate(spks) if int(s) in keep_set]
                    if not sel:
                        continue
                    f_cat = np.concatenate([feat[f_off[i]:f_off[i + 1]] for i in sel])
                    t_cat = np.concatenate([text[t_off[i]:t_off[i + 1]] for i in sel])
                    l_arr = lens[sel]
                    tl_arr = tlens[sel]
                    s_arr = spks[sel]
                    if label == 'male':
                        out_p = os.path.join(out_dir, f'male_{m_idx:04d}.npz')
                        m_idx += 1
                        m_clips += len(sel)
                    else:
                        out_p = os.path.join(out_dir, f'female_{f_idx:04d}.npz')
                        f_idx += 1
                        f_clips += len(sel)
                    np.savez(out_p, feat=f_cat, lens=l_arr, text=t_cat, text_lens=tl_arr, speaker=s_arr)
    print(f'[split_gender] male: {m_clips} clips ({m_idx} shards) | female: {f_clips} clips ({f_idx} shards)', flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--src_dirs', nargs='+', required=True)
    ap.add_argument('--male_out', required=True)
    ap.add_argument('--female_out', required=True)
    a = ap.parse_args()
    split_shards(a.src_dirs, a.male_out, a.female_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
