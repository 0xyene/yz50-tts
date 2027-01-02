"""4-subprocess RAM-isolated VoxCPM2 48 kHz Alperen voice-cloning & distillation pipeline.

Designed to stay <6 GB host RAM on Colab T4 (12.7 GB RAM) AND scale cleanly on L4/A100:
  --step prompts : Pick N stratified leak-free Turkish prompts + build real Alperen reference WAVs.
  --step clone   : Load ONLY VoxCPM2 (4.96 GB), synthesize K takes/prompt to raw_wav/ (resumable).
  --step filter  : Load ONLY Whisper + 11-band timbre_z + F0 [95..138 Hz] + ö-start + pause Best-of-K gate.
  --step encode  : Load ONLY AudioVAE2, encode passing winners -> audiovae2/distill_v2_*.npz (speaker=6).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import zlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, 'exp')):
    if p not in sys.path:
        sys.path.insert(0, p)


def step_prompts(a: argparse.Namespace) -> None:
    import soundfile as sf
    from pipeline import distill_v2 as D
    from pipeline.core import SR, resample

    os.makedirs(a.out, exist_ok=True)
    refs_dir = os.path.join(a.out, 'refs')
    os.makedirs(refs_dir, exist_ok=True)

    clips, val = D.load_me_raw(a.me)
    leak = D.build_leak_check(val_texts=val)
    rows = D.alania_domain_texts(max_rows=100_000)
    items = D.pick_conversational_prompts(rows, a.n, leak, seed=a.seed)
    with open(os.path.join(a.out, 'prompts.json'), 'w', encoding='utf-8') as f:
        json.dump(items, f, ensure_ascii=False, indent=1)

    # Build 6 clean ~20-25s concatenated reference clips from real Alperen recordings (Alania-2 §8 optimal ref len)
    good = sorted(
        [(cid, resample(w.astype(np.float32), sr, SR)) for cid, _, w, sr in clips if len(w) / sr >= 2.0],
        key=lambda x: -len(x[1]),
    )
    ref_paths = []
    gap = np.zeros(int(0.25 * SR), dtype=np.float32)
    for k in range(6):
        chunk, tot = [], 0.0
        for j in range(k, len(good), 6):
            w = good[j][1]
            chunk.extend([w, gap])
            tot += len(w) / SR
            if tot >= 22.0:
                break
        if chunk:
            rp = os.path.join(refs_dir, f'ref_{k}.wav')
            sf.write(rp, np.concatenate(chunk), SR)
            ref_paths.append(rp)
    with open(os.path.join(a.out, 'refs.json'), 'w', encoding='utf-8') as f:
        json.dump(ref_paths, f)
    print(f'[iso:prompts] {len(items)} prompts, {len(ref_paths)} clean 22s refs from {len(clips)} real clips', flush=True)


def step_clone(a: argparse.Namespace) -> None:
    import soundfile as sf
    from pipeline import distill as legacy_distill

    items = json.load(open(os.path.join(a.out, 'prompts.json'), encoding='utf-8'))
    refs = json.load(open(os.path.join(a.out, 'refs.json'), encoding='utf-8'))
    raw_dir = os.path.join(a.out, 'raw_wav')
    os.makedirs(raw_dir, exist_ok=True)

    teacher = legacy_distill.VoxCPM2(lora=a.lora)
    done = 0
    for idx, it in enumerate(items):
        key = str(it['id'])
        for k in range(a.k):
            wp = os.path.join(raw_dir, f'{key}__k{k}.wav')
            if os.path.exists(wp):
                done += 1
                continue
            seed = zlib.crc32(f'{key}|iso|{k}'.encode('utf-8'))
            ref = refs[seed % len(refs)]
            y, sr = teacher.speak(it['text'], ref, seed)
            sf.write(wp, y.astype(np.float32), sr)
            done += 1
        if (idx + 1) % 50 == 0 or idx + 1 == len(items):
            print(f'[iso:clone] {idx + 1}/{len(items)} prompts ({done} takes on disk)', flush=True)


def step_filter(a: argparse.Namespace) -> None:
    import soundfile as sf
    import lab
    from exp import timbre as T
    from pipeline import core, distill_v2 as D
    from pipeline.core import SR, median_f0, resample

    lab.preload_cuda_libs()
    items = json.load(open(os.path.join(a.out, 'prompts.json'), encoding='utf-8'))
    raw_dir = os.path.join(a.out, 'raw_wav')
    clips, _ = D.load_me_raw(a.me)
    timbre_ref = T.fit_speaker_profile([(w, sr) for _, _, w, sr in clips])
    asr = core.Whisper(a.whisper)
    writer = D.DistillV2Writer(a.out, out_sr=48000, vae=None)

    reasons = collections.Counter()
    kept_f0 = []
    for idx, it in enumerate(items):
        key = str(it['id'])
        if key in writer.done:
            continue
        cands = []
        fails = []
        for k in range(a.k):
            wp = os.path.join(raw_dir, f'{key}__k{k}.wav')
            if not os.path.exists(wp):
                continue
            y, sr = sf.read(wp, dtype='float32')
            if y.ndim > 1:
                y = y.mean(1)
            # Strict male Alperen F0 gate (kills 178 Hz female/tiz bleed!)
            f0 = median_f0(resample(y, sr, SR)) or 0.0
            if not (a.min_f0 <= f0 <= a.max_f0):
                fails.append('f0_out_of_band')
                continue
            ev = D.evaluate_take(
                y, sr, it['text'],
                asr_fn=asr, timbre_ref=timbre_ref, voice=None, utmos_fn=None,
                max_wer=a.max_wer, max_cer=a.max_cer, max_start_cer=0.15,
                max_timbre_z=a.max_timbre_z, min_cps=13.5, max_cps=20.0,
            )
            ev['take_idx'] = k
            ev['f0_hz'] = f0
            cands.append(ev)
            if not ev['ok']:
                fails.append(str(ev['reason']))
        winner = D.select_best_of_k(cands)
        if winner is not None:
            p, tz = winner['prosody'], winner['timbre']
            kept_f0.append(winner['f0_hz'])
            writer.add(
                key, winner['wav'], winner['sr'], it['text'],
                cat=it.get('cat', 'other'),
                wer=round(winner['wer'], 4), cer=round(winner['cer'], 4),
                start_cer=round(winner['start']['start_cer'], 4),
                f0_hz=round(winner['f0_hz'], 1),
                timbre_z=round(tz['z_score'], 4), timbre_band=tz['max_err_band'],
                pauses=int(p['pauses']), chars_per_s=round(p['chars_per_s'], 2),
                rank_score=round(winner['rank_score'], 4), picked_k=int(winner['take_idx']),
            )
        else:
            why = collections.Counter(fails).most_common(1)[0][0] if fails else 'missing'
            reasons[why] += 1
            writer.reject(key, why, text=it['text'], fails=fails)
        if (idx + 1) % 100 == 0 or idx + 1 == len(items):
            mf0 = float(np.median(kept_f0)) if kept_f0 else 0.0
            print(f'[iso:filter] {idx + 1}/{len(items)} | {writer.summary()} | med_f0={mf0:.1f}Hz | {dict(reasons.most_common(5))}', flush=True)
    writer.flush()


def step_encode(a: argparse.Namespace) -> None:
    import soundfile as sf
    from exp.audiovae2 import AudioVAE2
    from pipeline import core, distill_v2 as D
    from src.common import ME, SR, encode_text

    vae = AudioVAE2.from_pretrained(core.device())
    vae_dir = os.path.join(a.out, 'audiovae2')
    os.makedirs(vae_dir, exist_ok=True)
    rows = D.DistillV2Writer._lines(os.path.join(a.out, 'metadata.jsonl'))
    wavs, tids, spks = [], [], []
    for r in rows:
        rel = r.get('wav') or r.get('file') or f"wav/{r['key']}.wav"
        wp = rel if os.path.isabs(rel) else os.path.join(a.out, rel)
        if not os.path.exists(wp):
            wp = os.path.join(a.out, 'wav', os.path.basename(rel))
        if not os.path.exists(wp):
            continue
        ids = encode_text(r['text'])
        if not ids:
            continue
        y, sr = sf.read(wp, dtype='float32')
        if y.ndim > 1:
            y = y.mean(1)
        wavs.append(core.resample(y, sr, SR))
        tids.append(np.array(ids, dtype=np.int16))
        spks.append(ME)
    feats = []
    for i in range(0, len(wavs), 16):
        feats.extend([z.cpu().numpy().astype(np.float16) for z in vae.encode_batch(wavs[i:i + 16], SR)])
    if not feats:
        raise SystemExit('[iso:encode] 0 clips to encode!')
    out_p = os.path.join(vae_dir, 'distill_v2_0000.npz')
    tmp_p = out_p[:-4] + '.part.npz'
    np.savez(
        tmp_p,
        feat=np.concatenate(feats),
        lens=np.array([len(f) for f in feats], dtype=np.int32),
        text=np.concatenate(tids).astype(np.int16),
        text_lens=np.array([len(t) for t in tids], dtype=np.int32),
        speaker=np.array(spks, dtype=np.int8),
    )
    os.replace(tmp_p, out_p)
    hrs = sum(len(f) for f in feats) / 25.0 / 3600.0
    open(os.path.join(vae_dir, 'distill_v2.complete'), 'w').write(json.dumps(dict(clips=len(feats), hours=round(hrs, 4))))
    print(f'[iso:encode] {len(feats)} clips ({hrs:.2f} h) -> {out_p}', flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', required=True, choices=['prompts', 'clone', 'filter', 'encode'])
    ap.add_argument('--me', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=1200)
    ap.add_argument('--k', type=int, default=2)
    ap.add_argument('--lora', default=None)
    ap.add_argument('--whisper', default='large-v3-turbo')
    ap.add_argument('--max_wer', type=float, default=0.06)
    ap.add_argument('--max_cer', type=float, default=0.03)
    ap.add_argument('--max_timbre_z', type=float, default=1.40)
    ap.add_argument('--min_f0', type=float, default=92.0)
    ap.add_argument('--max_f0', type=float, default=138.0)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    {'prompts': step_prompts, 'clone': step_clone, 'filter': step_filter, 'encode': step_encode}[a.step](a)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
