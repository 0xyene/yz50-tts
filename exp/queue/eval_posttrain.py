"""Evaluate v4 post-trained Alperen checkpoints on pick (99) + 11-band timbre_z + demo WAVs."""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, 'exp')):
    if p not in sys.path:
        sys.path.insert(0, p)

import lab
import timbre
from lab_v4_codec import Judge, Synth, load_run, score

DEMO_PROMPTS = [
    'Merhaba, ben Alperen. Bugün size küçük bir projeden bahsetmek istiyorum.',
    'Toplantı yarın sabah onda başlıyor, ama ben biraz geç kalabilirim.',
    'Boğaz ağrın geçmediyse, neden hala sıcak bir ıhlamur kaynatmıyorsun?',
    'Evet, tamamdır.',
    'Bir saniye bakayım, hemen dönüş yapıyorum.',
    'Ya açıkçası bunu ben de çok merak ediyorum, deneyip görelim.',
    'Yemekten sonra bulaşıkları makineye dizme işini bugün ben hallederim.',
    'Hoş geldin, nasılsın?',
]


def _speaker_sim(wavs, sr, me_raw_dir):
    try:
        import glob, numpy as np, soundfile as sf
        from pipeline import core
        spk = core.Speaker()
        ref_embs = []
        for p in sorted(glob.glob(os.path.join(me_raw_dir, '*.wav')))[:40]:
            y, rsr = sf.read(p, dtype='float32')
            if y.ndim > 1:
                y = y.mean(1)
            ref_embs.append(spk.embed(core.resample(y, rsr, core.SR)))
        if not ref_embs:
            return float('nan')
        centroid = np.mean(ref_embs, axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
        sims = []
        for w in wavs:
            if len(w) < sr // 4:
                continue
            e = spk.embed(core.resample(w.astype(np.float32), sr, core.SR))
            sims.append(float(np.dot(e, centroid) / (np.linalg.norm(e) + 1e-8)))
        return float(np.mean(sims)) if sims else float('nan')
    except Exception as e:
        print(f'[eval_posttrain] speaker sim skipped: {e}', flush=True)
        return float('nan')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--me_raw', required=True)
    ap.add_argument('--ckpts', nargs='+', required=True, help='name=path pairs')
    ap.add_argument('--spk_map', nargs='*', default=[], help='optional name=speaker_id overrides (default ME=6)')
    ap.add_argument('--temp', type=float, default=0.5)
    ap.add_argument('--n_steps', type=int, default=24)
    ap.add_argument('--n_sent', type=int, default=99)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    spk_overrides = {}
    for kv in a.spk_map:
        k, v = kv.split('=', 1)
        spk_overrides[k] = int(v)

    ref = timbre.load_reference(a.me_raw)
    judge = Judge(a.device, 'large-v3', print)
    summary = {}
    seen_paths = set()
    os.makedirs(os.path.join(a.out, 'wav'), exist_ok=True)

    for spec in a.ckpts:
        name, path = spec.split('=', 1)
        if not os.path.exists(path) or os.path.abspath(path) in seen_paths:
            continue
        seen_paths.add(os.path.abspath(path))
        spk_id = spk_overrides.get(name, lab.ME)
        model, norm = load_run(path, a.device)
        synth = Synth(model.c.kind, norm, a.device, feat=model.c.feat, n_steps=a.n_steps)
        res = score(model, synth, judge, a.device, a.n_sent, spk_id, 2.0, a.out, name, split='pick',
                    temp=a.temp, timbre_ref=ref if spk_id == lab.ME else None)
        wavs = synth(model, DEMO_PROMPTS, spk_id, cfg_scale=2.0, seed=42, temp=a.temp)
        for i, w in enumerate(wavs):
            lab.save_wav(os.path.join(a.out, 'wav', f'{name}_demo_{i}.wav'), w, synth.sr)
        sim = _speaker_sim(wavs, synth.sr, a.me_raw) if spk_id == lab.ME else float('nan')
        res['voice_sim_centroid'] = sim
        res['speaker'] = spk_id
        summary[name] = res
        tz = res.get('timbre_z', float('nan'))
        print(
            f"[{name}] spk={spk_id} WER={res['wer']*100:.1f}% CER={res['cer']*100:.1f}% "
            f"UTMOS={res['utmos']:.2f} pauses={res['pauses']:.2f} cps={res['cps']:.1f} "
            f"timbre_z={tz:.2f} voice_sim={sim:.3f}",
            flush=True,
        )

    out_json = os.path.join(a.out, 'posttrain_eval.json')
    with open(out_json, 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f'[eval_posttrain] saved {out_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
