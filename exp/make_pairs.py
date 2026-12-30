"""Good/bad take pairs for preference tuning (after Spero-1, arXiv 2612.08475): sample several takes per sentence
from a v3 checkpoint, score each one with no learned MOS predictor, keep (best, worst) when they differ enough.

Naturalness comes first, word errors are a limit (Alperen: natural voices run ~5% WER):
  hard defects  CER > 0.10, no end of speech, a silence > 1.2 s inside, pace outside 12..26 chars/s
  naturalness   pauses where the text has , ; : . ? ! inside it; pitch movement and spread near his real readings;
                pace near his (~20 chars/s on the clipped core)
chosen = most natural take with CER <= 0.05; rejected = a defective take if there is one, else the least natural.

python exp/make_pairs.py --ckpt v3.pt --texts a.jsonl b.jsonl --out pairs.npz [--n_text 1200 --takes 8]
"""
import os, sys, re, json, argparse, time, random
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import lab
from lab import FlatLM, ME, SR, FRAME_RATE, SEP, BOS, generate_all

REAL = dict(pitch_sd=3.2, move=0.32, cps=20.0)

def fast_prosody(w, n_chars):
    import librosa
    hop = 240
    rms = librosa.feature.rms(y=w, frame_length=1024, hop_length=hop)[0]
    if rms.max() <= 0: return None
    on = np.where(rms > 0.1 * rms.max())[0]
    core = rms[on[0]:on[-1] + 1] < 0.1 * rms.max()
    runs, r = [], 0
    for q in list(core) + [False]:
        if q: r += 1
        elif r: runs.append(r * hop / SR); r = 0
    f0 = librosa.yin(w, fmin=60, fmax=400, sr=SR, frame_length=1024, hop_length=hop)
    voiced = (rms > 0.15 * rms.max())[:len(f0)]
    v = f0[:len(voiced)][voiced]
    st = 12 * np.log2(v / np.median(v)) if len(v) > 10 else np.zeros(2)
    st = st[np.abs(st) < 12]                                   # drop octave errors
    dur = (on[-1] - on[0] + 1) * hop / SR
    return dict(pauses=sum(x >= 0.15 for x in runs), long_sil=max(runs, default=0), pitch_sd=float(np.std(st)),
                move=float(np.mean(np.abs(np.diff(st)))) if len(st) > 2 else 0.0, cps=n_chars / max(dur, 0.1), dur=dur)

def naturalness(p, n_punct):
    # lower is more natural
    return abs(p['pauses'] - n_punct) * 1.0 + abs(p['move'] - REAL['move']) / 0.05 + abs(p['pitch_sd'] - REAL['pitch_sd']) / 1.0 \
        + abs(p['cps'] - REAL['cps']) / 4.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--texts', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n_text', type=int, default=1200); ap.add_argument('--takes', type=int, default=8)
    ap.add_argument('--temp', type=float, default=0.9); ap.add_argument('--cfg', type=float, default=None)
    ap.add_argument('--batch', type=int, default=96); ap.add_argument('--whisper', default='large-v3')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(); dev = a.device; random.seed(0)
    texts = []
    for p in a.texts:
        for l in open(p):
            t = json.loads(l)['text']
            if 15 <= len(t) <= 160 and t not in texts: texts.append(t)
    random.shuffle(texts)
    # favour sentences with inner punctuation: that is where pauses are learned
    texts = sorted(texts, key=lambda t: -len(re.findall(r'[,;:.!?](?=\s)', t)))[:int(a.n_text * 0.7)] + texts[:int(a.n_text * 0.3)]
    texts = list(dict.fromkeys(texts))[:a.n_text]
    print(len(texts), 'sentences', flush=True)
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    model = FlatLM(dict(ck['cfg'], dropout=0.0)).to(dev).eval(); model.load_state_dict({k: v.float() for k, v in ck['model'].items()})
    g = a.cfg or ck.get('cfg_scale', 1.5)
    from transformers import MimiModel
    lab.preload_cuda_libs()
    from faster_whisper import WhisperModel
    from jiwer import cer
    import librosa
    mimi = MimiModel.from_pretrained('kyutai/mimi').to(dev).eval()
    asr = WhisperModel(a.whisper, device=dev, compute_type='float16' if dev == 'cuda' else 'int8')
    out, log, t0 = [], [], time.time()
    if os.path.exists(a.out) and os.path.exists(a.out.replace('.npy', '') + '.json'):     # resume after a disconnect
        out = [(d['text'], d['chosen'], d['rejected']) for d in np.load(a.out, allow_pickle=True)]
        log = json.load(open(a.out.replace('.npy', '') + '.json')); done = {d['text'] for d in log}
        texts = [t for t in texts if t not in done]; print('resuming with', len(out), 'pairs,', len(texts), 'sentences left', flush=True)
    gen = torch.Generator(device=dev).manual_seed(0)
    for s in range(0, len(texts), max(1, a.batch // a.takes)):
        chunk = texts[s:s + max(1, a.batch // a.takes)]
        items = [{'text': t} for t in chunk for _ in range(a.takes)]
        with torch.no_grad():
            codes = generate_all(model, items, ME, a.temp, 80, gen, g, dev, batch=len(items))
        for i, t in enumerate(chunk):
            ref = lab.normalize_tr(t); n_punct = len(re.findall(r'[,;:.!?](?=\s)', t)); scored = []
            for j in range(a.takes):
                cd = codes[i * a.takes + j]
                if len(cd) < 4: continue
                with torch.no_grad():
                    w = mimi.decode(torch.tensor(np.asarray(cd).T[None].astype(np.int64), device=dev)).audio_values[0, 0].float().cpu().numpy()
                segs, _ = asr.transcribe(librosa.resample(w, orig_sr=SR, target_sr=16000), language='tr', beam_size=1)
                e = cer(ref, lab.normalize_tr(' '.join(x.text for x in segs)) or '-')
                p = fast_prosody(w, len(ref))
                if p is None: continue
                defect = e > 0.10 or len(cd) >= int(15 * FRAME_RATE) - 1 or p['long_sil'] > 1.2 or not 12 <= p['cps'] <= 26
                scored.append(dict(j=j, cer=float(e), defect=bool(defect), nat=float(naturalness(p, n_punct)), **{k: float(v) for k, v in p.items()}, codes=cd))
            good = [x for x in scored if not x['defect'] and x['cer'] <= 0.05]
            if not good or len(scored) < 2: continue
            c = min(good, key=lambda x: x['nat'])
            bad = [x for x in scored if x['defect']] or [x for x in scored if x is not c]
            r = max(bad, key=lambda x: (x['defect'], x['nat']))
            if not r['defect'] and r['nat'] - c['nat'] < 1.0: continue           # too close to teach anything
            out.append((t, c['codes'], r['codes']))
            log.append(dict(text=t, n_punct=n_punct, chosen={k: v for k, v in c.items() if k != 'codes'},
                            rejected={k: v for k, v in r.items() if k != 'codes'}))
        print(f'{s + len(chunk)}/{len(texts)} sentences, {len(out)} pairs, {time.time() - t0:.0f}s', flush=True)
        if (s // max(1, a.batch // a.takes)) % 10 == 0: save(a.out, out, log)
    save(a.out, out, log)
    print('done', len(out), 'pairs')

def save(path, out, log):
    np.save(path, np.array([dict(text=t, chosen=np.asarray(c, np.int16), rejected=np.asarray(r, np.int16)) for t, c, r in out], dtype=object),
            allow_pickle=True)
    json.dump(log, open(path.replace('.npy', '') + '.json', 'w'), ensure_ascii=False, indent=0)

if __name__ == '__main__':
    main()
