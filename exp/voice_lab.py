# Voice fine-tune for a lab model (exp/lab.py architecture), scored the way train/v2_2_blend_eval scores v1 and v2:
# Freya-TR-Eval, every 5th sentence (99) to pick, the other 396 to check the winner; faster-whisper large-v3 after an
# 8 kHz round trip; voice similarity = WavLM x-vector cosine to the mean of Alperen's Mimi-decoded readings.
#   python exp/voice_lab.py --pre <big.pt> --me_read <tokens/me_read> --distill <tokens/me_distill> --out <dir>
# Trains two fine-tunes that differ only in the cloned clips, blends them with the pretrained weights, and keeps every
# result in <out>/voice.json (a rerun skips what is there). The winner is saved as <out>/tts_v3_<name>.pt (bf16 + cfg).
import os, sys, glob, json, time, argparse
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab

def make_data(me_read, distill, root, alania=None, n_alania=3, repeat=20):
    # one folder lab.train can read, the v1/v2 recipe: 3 Alania files (~11 h, keeps the model speaking clearly) + the 15 min
    # of real readings x20 + the cloned clips, and the real readings' val set. Without the Alania files the model
    # memorises the readings within 200 steps.
    me_read = os.path.abspath(me_read)
    distill = [os.path.abspath(d) for d in distill.split(',')] if distill else []      # several clone folders: a,b
    os.makedirs(root, exist_ok=True)
    for f in glob.glob(f'{root}/*.npz'): os.remove(f)
    for i in range(repeat): os.symlink(f'{me_read}/train_read.npz', f'{root}/train_r{i:02d}.npz')
    for j, d in enumerate(distill):
        for p in sorted(glob.glob(f'{d}/train_*.npz')): os.symlink(p, f'{root}/train_d{j}_{os.path.basename(p)[6:]}')
    for p in sorted(glob.glob(f'{os.path.abspath(alania)}/train_*.npz'))[:n_alania] if alania else []:
        os.symlink(p, f'{root}/train_a{os.path.basename(p)[6:]}')
    os.symlink(f'{me_read}/val.npz', f'{root}/val.npz')
    return root

def blend(pre, ft, a): return {k: torch.lerp(pre[k].float(), ft[k].float(), a) for k in pre}

class Judge(lab.Scorer):
    def __init__(s, dev, me_read):
        super().__init__(dev, n_sent=495)
        from huggingface_hub import hf_hub_download
        p = hf_hub_download('freyavoice/freya-tr-eval', 'freya_tr_eval.jsonl', repo_type='dataset')
        items = [json.loads(l) for l in open(p, encoding='utf-8')]
        s.pick, s.held = items[::5], [it for i, it in enumerate(items) if i % 5]
        from transformers import AutoFeatureExtractor, WavLMForXVector
        s.fe = AutoFeatureExtractor.from_pretrained('microsoft/wavlm-base-plus-sv')
        s.sv = WavLMForXVector.from_pretrained('microsoft/wavlm-base-plus-sv').to(dev).eval()
        s.ref = F.normalize(s.embed(s.clips(f'{me_read}/train_read.npz', 40)).mean(0), dim=-1)
        s.sim_real = float((s.embed(s.clips(f'{me_read}/val.npz', 13)) @ s.ref).mean())
    @torch.no_grad()
    def embed(s, wavs):
        from scipy.signal import resample_poly
        x = [resample_poly(a, 2, 3).astype(np.float32) for a in wavs]
        out = []
        for i in range(0, len(x), 16):
            inp = s.fe(x[i:i + 16], sampling_rate=16000, return_tensors='pt', padding=True).to(s.dev)
            out.append(F.normalize(s.sv(**inp).embeddings, dim=-1).float().cpu())
        return torch.cat(out)
    def clips(s, path, n):
        smp = lab.load_samples([path], lab.N_CB_ALL)
        return [s.decode(smp[k][1]) for k in np.linspace(0, len(smp) - 1, min(n, len(smp))).astype(int)]
    @torch.no_grad()
    def measure(s, model, sel, cfg_scale=1.0, tag=lab.ME, seed=0):
        from jiwer import wer, cer
        model.eval(); gen = torch.Generator(device=s.dev).manual_seed(seed)
        groups = {}
        for i, it in enumerate(sel): groups.setdefault(len(lab.encode_text(it['text'])), []).append(i)
        codes = [None] * len(sel)
        amp = torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=s.dev == 'cuda')
        with amp:
            for ids in groups.values():
                prompts = [[lab.BOS, tag] + lab.encode_text(sel[i]['text']) + [lab.SEP] for i in ids]
                for i, cd in zip(ids, model.generate(prompts, int(15 * lab.FRAME_RATE), 0.8, 80, gen, cfg_scale)): codes[i] = cd
        wavs = [s.decode(cd) for cd in codes]
        refs = [lab.normalize_tr(it['text']) for it in sel]; hyps = [lab.normalize_tr(s.transcribe(a)) or '-' for a in wavs]
        cps = sum(len(it['text']) for it in sel) / max(1e-6, sum(len(a) for a in wavs) / lab.SR)
        return dict(wer=wer(refs, hyps), cer=cer(refs, hyps), sim=float((s.embed(wavs) @ s.ref).mean()), n=len(sel),
                    chars_per_s=cps), wavs

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pre', required=True); ap.add_argument('--me_read', required=True); ap.add_argument('--distill', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--alania', default='/content/data/alania', help='pretraining tokens mixed into the fine-tune')
    ap.add_argument('--steps_to_try', type=int, nargs='+', default=[300, 900, 1500])
    ap.add_argument('--alphas', type=float, nargs='+', default=[0.7, 0.85, 1.0])
    ap.add_argument('--cfgs', type=float, nargs='+', default=[1.0, 2.0])
    ap.add_argument('--no_clean', action='store_true', help='skip the fine-tune without clones')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args(); dev = a.device; os.makedirs(a.out, exist_ok=True)
    path = f'{a.out}/voice.json'
    res = json.load(open(path)) if os.path.exists(path) else {}
    def keep(k, v):
        res[k] = v; json.dump(res, open(path + '.part', 'w'), indent=1); os.replace(path + '.part', path)
    pre_ck = torch.load(a.pre, map_location='cpu', weights_only=False); base_cfg = pre_ck['cfg']
    # 1. the two fine-tunes (same settings; only the data differs)
    for run, distill in ([] if a.no_clean else [('voice_clean', None)]) + [('voice_distill', a.distill)]:
        if os.path.exists(f'{a.out}/{run}.pt'): continue
        # docmask: the readings repeat 20x, and packed rows would otherwise put a clip next to its own copy, which the
        # model then just copies (training loss 0.01 by step 200 in the first attempt)
        c = dict(base_cfg, name=run, init=a.pre, steps=a.steps, lr=5e-5, min_lr=5e-6, warmup=100, muon_lr=0.0017,
                 n_evals=15, save_every=100, data_files=10 ** 6, docmask=True)
        root = make_data(a.me_read, distill, f'/content/data/{run}', alania=a.alania)
        model, info = lab.train(c, root, a.out, dev, lambda m: print(m, flush=True))
        keep(f'{run}|train', dict(hist=info['hist'], train_hours=info['train_hours']))
        del model; torch.cuda.empty_cache()
    # 2. candidates on the 99 picking sentences
    import gc; gc.collect(); torch.cuda.empty_cache()
    judge = Judge(dev, a.me_read)
    keep('real_recordings', dict(sim=judge.sim_real))
    pre = pre_ck['model']
    def load(name, alpha):
        m = lab.build_model(dict(base_cfg, dropout=0.0)).to(dev)
        if name == 'pretrain': m.load_state_dict({k: v.float() for k, v in pre.items()}); return m
        ft = torch.load(f'{a.out}/{name}.pt', map_location='cpu', weights_only=False)['model']
        m.load_state_dict(blend(pre, ft, alpha)); return m
    cands = [('pretrain', 1.0, g) for g in a.cfgs]
    for st in a.steps_to_try:
        cands += [(f'voice_distill_step{st:05d}', al, g) for al in a.alphas for g in a.cfgs]
    if not a.no_clean:
        cands += [(name, 1.0, g) for name in ('voice_clean_step00300', 'voice_clean_step01500') for g in a.cfgs]
    for name, al, g in cands:
        key = f'{name}|a{al}|cfg{g}'
        if key in res: continue
        t0 = time.time(); m = load(name, al)
        r, wavs = judge.measure(m, judge.pick, g)
        lab.save_wav(f'{a.out}/{key.replace("|", "_")}.wav', wavs[0])
        keep(key, r); del m; torch.cuda.empty_cache()
        print(f"{key:45s} WER {r['wer']:6.1%} CER {r['cer']:6.1%} sim {r['sim']:.3f} {r['chars_per_s']:.1f} chars/s | {time.time() - t0:.0f} s", flush=True)
    # 3. winner: lowest WER among those at least as close to the voice as v2 (0.918) minus 0.005, then the 396 held-out
    ok = [k for k in res if '|cfg' in k and not k.startswith('pretrain') and '|held' not in k and res[k]['sim'] >= 0.913]
    win = min(ok, key=lambda k: res[k]['wer']) if ok else min((k for k in res if '|cfg' in k and '|held' not in k), key=lambda k: -res[k]['sim'])
    print('winner on the picking set:', win, res[win], flush=True)
    if win + '|held' not in res:
        name, al, g = win.split('|'); m = load(name, float(al[1:]))
        r, wavs = judge.measure(m, judge.held, float(g[3:]))
        keep(win + '|held', r)
        for i in range(3): lab.save_wav(f'{a.out}/held_{i}.wav', wavs[i])
        out = f"{a.out}/tts_v3_{name}_{al}_{g}.pt"
        torch.save(dict(model={k: v.to(torch.bfloat16) for k, v in m.state_dict().items()}, cfg=base_cfg, src=name,
                        alpha=float(al[1:]), cfg_scale=float(g[3:])), out)
        print('saved', out, flush=True)
    print('held-out:', win, res[win + '|held'], '| v2 for reference: WER 6.5%, sim 0.918; v1: 12.6%, 0.926', flush=True)
