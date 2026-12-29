"""Score v3 checkpoints on naturalness first, word errors second, on held-out Freya sentences (the same Whisper
large-v3 / 8 kHz protocol as lab.Scorer) and save the 6 listening sentences of exp/bestof.py for each.

python exp/eval_nat.py --ckpts a.pt b.pt --out evaldir [--n_sent 150 --seeds 0 1]
"""
import os, sys, re, json, argparse, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import lab
from lab import FlatLM, ME, SR, FRAME_RATE, Scorer, generate_all, save_wav
from make_pairs import fast_prosody, naturalness
from bestof import TEXTS

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpts', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n_sent', type=int, default=150); ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(); dev = a.device; os.makedirs(f'{a.out}/wav', exist_ok=True)
    from jiwer import wer, cer
    sc = Scorer(dev, a.n_sent)
    path = f'{a.out}/eval.json'; res = json.load(open(path)) if os.path.exists(path) else {}
    for p in a.ckpts:
        name = os.path.basename(p).replace('.pt', '')
        if name in res: print(name, 'done before'); continue
        ck = torch.load(p, map_location='cpu', weights_only=False)
        m = FlatLM(dict(ck['cfg'], dropout=0.0)).to(dev).eval(); m.load_state_dict({k: v.float() for k, v in ck['model'].items()})
        g = ck.get('cfg_scale', 1.5); rows = []; refs, hyps = [], []
        for sd in a.seeds:
            codes = generate_all(m, sc.items, ME, 0.8, 80, torch.Generator(device=dev).manual_seed(sd), g, dev)
            for it, cd in zip(sc.items, codes):
                w = sc.decode(cd); ref = lab.normalize_tr(it['text']); hyp = lab.normalize_tr(sc.transcribe(w)) or '-'
                refs.append(ref); hyps.append(hyp)
                pr = fast_prosody(w, len(ref)); n_punct = len(re.findall(r'[,;:.!?](?=\s)', it['text']))
                if pr: rows.append(dict(pr, n_punct=n_punct, nat=naturalness(pr, n_punct), runaway=len(cd) >= int(15 * FRAME_RATE) - 1))
        demo = generate_all(m, [{'text': t} for t in TEXTS], ME, 0.8, 80, torch.Generator(device=dev).manual_seed(0), g, dev)
        for i, cd in enumerate(demo): save_wav(f'{a.out}/wav/{name}_{i}.wav', sc.decode(cd))
        P = lambda k: float(np.mean([r[k] for r in rows]))
        res[name] = dict(wer=wer(refs, hyps), cer=cer(refs, hyps), nat=P('nat'), pauses=P('pauses'), punct=P('n_punct'),
                         pause_ratio=P('pauses') / max(P('n_punct'), 1e-6), move=P('move'), pitch_sd=P('pitch_sd'), cps=P('cps'),
                         runaway=P('runaway'), n=len(refs))
        r = res[name]
        print(f"{name}: WER {r['wer']:.1%} CER {r['cer']:.1%} | nat {r['nat']:.2f} pauses {r['pauses']:.2f}/{r['punct']:.2f} "
              f"move {r['move']:.3f} pitch_sd {r['pitch_sd']:.2f} cps {r['cps']:.1f} runaway {r['runaway']:.1%}", flush=True)
        json.dump(res, open(path, 'w'), indent=1)
        del m; torch.cuda.empty_cache() if dev == 'cuda' else None

if __name__ == '__main__':
    main()
