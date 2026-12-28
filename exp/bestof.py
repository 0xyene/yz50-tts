"""No-training fixes for v3's robotic sound, after Spero-1 (arXiv 2612.08475): sample several takes, drop the
defective ones, keep the one whose prosody is closest to Alperen's real readings. Plus: pauses at punctuation by
synthesising each clause on its own and joining with short silences. Mac CPU.

python exp/bestof.py --ckpt tts_v3_...a0.6_cfg1.5.pt --out nat/bestof [--n 6]
"""
import os, sys, re, json, argparse, time
import numpy as np, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(__file__))
import lab
from lab import FlatLM, ME, SR, generate_all
from naturalness import prosody

# his held-out readings average 3.2 semitones pitch spread and 0.32 semitones movement per 10 ms frame
REAL_PITCH_SD, REAL_MOVE = 3.2, 0.32
TEXTS = [
    'Merhaba, ben Alperen. Bugün size küçük bir projeden bahsetmek istiyorum.',
    'Toplantı yarın sabah onda başlıyor, ama ben biraz geç kalabilirim.',
    'Bu modeli sıfırdan eğittik, yani hiçbir hazır ses modelini kullanmadık.',
    'Hava çok güzel olduğu için, akşam sahilde yürüyüşe çıkmayı düşünüyoruz.',
    'Sence bu ses gerçekten bana benziyor mu, yoksa hâlâ biraz robotik mi?',
    'İlk denemelerde model hiç konuşamıyordu. Şimdi ise neredeyse hatasız okuyor.',
]

def clauses(text):
    # split after , ; : and sentence ends, keep the mark with its clause
    parts = [p.strip() for p in re.split(r'(?<=[,;:.!?])\s+', text) if p.strip()]
    return parts

def join(wavs, marks):
    out = []
    for w, m in zip(wavs, marks):
        f = int(0.01 * SR); w = w.copy(); w[:f] *= np.linspace(0, 1, f); w[-f:] *= np.linspace(1, 0, f)
        out += [w, np.zeros(int({',': 0.18, ';': 0.25, ':': 0.25}.get(m, 0.35) * SR), np.float32)]
    return np.concatenate(out[:-1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=6); ap.add_argument('--whisper', default='large-v3-turbo')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(os.cpu_count())
    from transformers import MimiModel
    from faster_whisper import WhisperModel
    from jiwer import cer
    mimi = MimiModel.from_pretrained('kyutai/mimi').eval()
    asr = WhisperModel(a.whisper, device='cpu', compute_type='int8')
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    model = FlatLM(dict(ck['cfg'], dropout=0.0)).eval(); model.load_state_dict({k: v.float() for k, v in ck['model'].items()})
    g_scale = ck.get('cfg_scale', 1.5)
    dec = lambda c: mimi.decode(torch.tensor(np.asarray(c).T[None].astype(np.int64))).audio_values[0, 0].float().numpy()
    def hear(w):
        import librosa
        segs, _ = asr.transcribe(librosa.resample(w, orig_sr=SR, target_sr=16000), language='tr', beam_size=1)
        return ' '.join(s.text for s in segs)
    def takes(texts, n, seed=0):
        items = [{'text': t} for t in texts for _ in range(n)]
        with torch.no_grad():
            cs = generate_all(model, items, ME, 0.8, 80, torch.Generator().manual_seed(seed), g_scale, 'cpu', batch=len(items))
            return [[dec(cs[i * n + j]) if len(cs[i * n + j]) > 2 else np.zeros(SR // 10, np.float32) for j in range(n)] for i in range(len(texts))]
    def pick(text, ws, n_pause):
        best, log = None, []
        for j, w in enumerate(ws):
            ref = lab.normalize_tr(text); hyp = lab.normalize_tr(hear(w)) or '-'
            p = prosody(w, len(ref)); e = cer(ref, hyp)
            ok = bool(e <= 0.08 and 12 <= p.get('chars_per_s', 0) <= 24)
            # closest prosody to his real readings, pauses where the text has internal punctuation
            d = abs(p.get('pitch_sd_st', 0) - REAL_PITCH_SD) / 1.0 + abs(p.get('pitch_move_st', 0) - REAL_MOVE) / 0.1 \
                + abs(p.get('pauses', 0) - n_pause) * 0.5
            key = (not ok, round(e, 2), d)
            log.append(dict(j=j, cer=float(e), ok=bool(ok), d=float(d), **{k: p.get(k) for k in ('pitch_sd_st', 'pitch_move_st', 'pauses', 'chars_per_s')}))
            if best is None or key < best[0]: best = (key, j)
        return best[1], log

    report = []
    t0 = time.time()
    whole = takes(TEXTS, a.n)
    print(f'whole-sentence takes {time.time() - t0:.0f}s', flush=True)
    for i, text in enumerate(TEXTS):
        n_pause = len(re.findall(r'[,;:.!?](?=\s)', text))
        j, log = pick(text, whole[i], n_pause)
        sf.write(f'{a.out}/{i}_a_shipped.wav', whole[i][0], SR)          # what the app plays today (seed 0)
        sf.write(f'{a.out}/{i}_b_bestof{a.n}.wav', whole[i][j], SR)
        # clause by clause, best of 3 for each clause, joined with short pauses
        cl = clauses(text); cw = takes(cl, 3, seed=1)
        chosen = [cw[k][pick(c, cw[k], 0)[0]] for k, c in enumerate(cl)]
        sf.write(f'{a.out}/{i}_c_clauses.wav', join(chosen, [c[-1] for c in cl]), SR)
        report.append(dict(text=text, picked=j, takes=log))
        print(i, 'picked', j, [(round(l['cer'], 2), round(l['d'], 1)) for l in log], flush=True)
    json.dump(report, open(f'{a.out}/report.json', 'w'), indent=1, ensure_ascii=False)
    print(f'done {time.time() - t0:.0f}s')

if __name__ == '__main__':
    main()
