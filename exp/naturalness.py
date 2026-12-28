"""Where does v3's robotic sound come from? Runs on a Mac CPU, no training.

Compares, on Alperen's 13 held-out readings (never seen in fine-tuning):
  real        his recording
  mimi8       the same recording through Mimi with the 8 codebooks the model uses (the codec ceiling)
  mimi32      the same through all 32 codebooks (how much the 8-codebook cut costs)
  clone/slow  distilled clones as the model saw them (normal speed, slowed 0.87x)
  v3 at several settings: blend alpha (0.6 = shipped, 1.0 = fine-tune only), guidance, temperature
and measures prosody: pitch spread (semitones), pitch movement, voiced share, pauses, pace.
Flat pitch and even pacing are what "robotic" usually means for a codec LM.

python exp/naturalness.py --pre big.pt --ft voice_distill_step00900.pt --raw me_raw --val val.npz --clones a.npz b.npz --out nat
"""
import os, sys, json, argparse, time
import numpy as np, torch, librosa, soundfile as sf
sys.path.insert(0, os.path.dirname(__file__))
import lab
from lab import FlatLM, SEP, ME, SR, FRAME_RATE, AUDIO_BASE, N_CB_ALL, CB_SIZE, CHAR_BASE, CHARS, generate_all

itos = {CHAR_BASE + i: c for i, c in enumerate(CHARS)}

def pace(w, n_chars=None):
    # pauses = runs of low energy >= 150 ms inside the clip; pace without the silence at the ends. {} for a silent clip
    rms = librosa.feature.rms(y=w.astype(np.float32), frame_length=1024, hop_length=240)[0]
    on = np.where(rms > 0.1 * rms.max())[0]
    if len(on) == 0: return {}
    core = rms[on[0]:on[-1] + 1] < 0.1 * rms.max()
    runs, r = [], 0
    for q in core:
        if q: r += 1
        else:
            if r: runs.append(r); r = 0
    pauses = [x for x in runs if x * 0.01 >= 0.15]
    dur = (on[-1] - on[0] + 1) * 0.01
    out = dict(pauses=len(pauses), pause_s=float(sum(pauses) * 0.01), dur_s=float(dur))
    if n_chars: out['chars_per_s'] = n_chars / dur
    return out

def prosody(w, n_chars=None):
    # pitch from pyin on voiced frames, plus pace()
    w = w.astype(np.float32)
    f0, vflag, _ = librosa.pyin(w, fmin=60, fmax=400, sr=SR, frame_length=1024, hop_length=240)
    v = f0[vflag & ~np.isnan(f0)]
    st = 12 * np.log2(v / np.median(v)) if len(v) > 10 else np.array([0.0])
    d = np.abs(np.diff(st)) if len(st) > 2 else np.array([0.0])
    p = pace(w, n_chars)
    if not p: return {}
    return dict(pitch_sd_st=float(np.std(st)), pitch_range_st=float(np.percentile(st, 90) - np.percentile(st, 10)),
                pitch_move_st=float(np.mean(d)), voiced=float(vflag.mean()), f0_med=float(np.median(v)) if len(v) else 0.0, **p)

def samples(path):
    d = np.load(path); t, l = d['tokens'].astype(np.int64), d['lens']
    st = np.concatenate([[0], np.cumsum(l)[:-1]])
    for a, n in zip(st, l):
        q = t[a:a + n]; j = int(np.argmax(q == SEP))
        text = ''.join(itos.get(int(x), '') for x in q[2:j])
        au = q[j + 1:-1] - AUDIO_BASE; m = len(au) // N_CB_ALL
        yield text, (au[:m * N_CB_ALL].reshape(m, N_CB_ALL) % CB_SIZE)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pre', required=True); ap.add_argument('--ft', required=True)
    ap.add_argument('--raw', required=True); ap.add_argument('--val', required=True)
    ap.add_argument('--clones', nargs='*', default=[]); ap.add_argument('--slow', nargs='*', default=[])
    ap.add_argument('--out', required=True); ap.add_argument('--n_text', type=int, default=8)
    ap.add_argument('--seeds', type=int, default=4)
    a = ap.parse_args(); os.makedirs(f'{a.out}/wav', exist_ok=True)
    torch.set_num_threads(os.cpu_count())
    from transformers import MimiModel
    mimi = MimiModel.from_pretrained('kyutai/mimi').eval()
    dec = lambda c: mimi.decode(torch.tensor(np.asarray(c).T[None].astype(np.int64))).audio_values[0, 0].float().numpy()
    rows = []
    def add(kind, i, w, text):
        sf.write(f'{a.out}/wav/{kind}_{i}.wav', w, SR)
        p = prosody(w, len(lab.norm_text(text))); p.update(kind=kind, i=i, text=text); rows.append(p)

    # 1. real readings and their codec round trips
    meta = {lab.norm_text(json.loads(l)['text']): json.loads(l)['id'] for l in open(f'{a.raw}/metadata.jsonl')}
    val = [(t, c) for t, c in samples(a.val)][:a.n_text]
    texts = []
    with torch.no_grad():
        for i, (text, codes) in enumerate(val):
            texts.append(text)
            rid = meta.get(lab.norm_text(text))
            if rid is None: print('no recording for', text); continue
            w, _ = librosa.load(f'{a.raw}/{rid}.wav', sr=SR); w = w[:int(12 * SR)]
            add('real', i, w, text)
            x = torch.tensor(w)[None, None]
            for k in (8, 32):
                c = mimi.encode(x, num_quantizers=k).audio_codes
                add(f'mimi{k}', i, mimi.decode(c).audio_values[0, 0].numpy(), text)
        # 2. clones as the model saw them
        for kind, paths in (('clone', a.clones), ('slow', a.slow)):
            n = 0
            for p in paths:
                for text, codes in samples(p):
                    if n >= a.n_text: break
                    add(kind, n, dec(codes), text); n += 1
    print('reference clips done', flush=True)

    # 3. v3 at several settings, a few seeds each
    pre = torch.load(a.pre, map_location='cpu', weights_only=False); ft = torch.load(a.ft, map_location='cpu', weights_only=False)
    cfg = dict(ft['cfg'], dropout=0.0)
    settings = [('v3_shipped', 0.6, 1.5, 0.8, 80), ('v3_ft_only', 1.0, 1.5, 0.8, 80), ('v3_a0.8', 0.8, 1.5, 0.8, 80),
                ('v3_temp1.0', 0.6, 1.5, 1.0, 80), ('v3_temp0.6', 0.6, 1.5, 0.6, 80),
                ('v3_cfg1.0', 0.6, 1.0, 0.8, 80), ('v3_cfg2.5', 0.6, 2.5, 0.8, 80), ('v3_topk250', 0.6, 1.5, 0.9, 250)]
    model = FlatLM(cfg).eval(); cur = None
    items = [{'text': t} for t in texts for _ in range(a.seeds)]
    for name, alpha, g, temp, k in settings:
        if alpha != cur:
            model.load_state_dict({n: torch.lerp(pre['model'][n].float(), ft['model'][n].float(), alpha) for n in ft['model']}); cur = alpha
        t0 = time.time()
        with torch.no_grad():
            codes = generate_all(model, items, ME, temp, k, torch.Generator().manual_seed(0), g, 'cpu', batch=len(items))
            for j, cd in enumerate(codes):
                if len(cd) < 3: continue
                add(f'{name}', f'{j // a.seeds}s{j % a.seeds}', dec(cd), items[j]['text'])
        print(name, f'{time.time() - t0:.0f}s', flush=True)
        json.dump(rows, open(f'{a.out}/rows.json', 'w'), indent=0)

    keys = ['pitch_sd_st', 'pitch_range_st', 'pitch_move_st', 'voiced', 'pauses', 'chars_per_s']
    kinds = list(dict.fromkeys(r['kind'] for r in rows))
    print(f"{'kind':12s} " + ' '.join(f'{k:>14s}' for k in keys) + '   n')
    for kd in kinds:
        rs = [r for r in rows if r['kind'] == kd and 'pitch_sd_st' in r]
        print(f'{kd:12s} ' + ' '.join(f'{np.mean([r[k] for r in rs if k in r]):14.3f}' for k in keys) + f'   {len(rs)}')
    json.dump(rows, open(f'{a.out}/rows.json', 'w'), indent=0)

if __name__ == '__main__':
    main()
