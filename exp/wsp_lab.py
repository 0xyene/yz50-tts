"""Zero-GPU screening of weight-space merges of v3 (exp/wsp.py), on a Mac CPU. No training.

  python exp/wsp_lab.py                 all steps; finished parts of the results file are kept, so a rerun resumes
  python exp/wsp_lab.py --steps A B     diagnostics and validation NLL only

A  where the fine-tune changed the weights, and where the two fine-tunes (before / after slowed clones) differ
B  NLL of Alperen's 13 validation readings under many merges
C  the main recipes on pick25: generate, 8 kHz Whisper round trip, voice similarity, pauses and pace

pick25 = every 20th sentence of Freya-TR-Eval, 25 of the 99 used for picking. The held-out 396 are never parsed here.
ft_3d = the raw fine-tune on readings + slowed (WSOLA) clones; v3 is lerp(big, ft_3d, 0.6).
ft_3c = the fine-tune before the slowing, solved back out of its 0.7 blend.
"""
import os, sys, json, math, time, argparse, itertools, re
os.environ['HF_HUB_OFFLINE'] = '1'                                              # cached models only; nothing leaves this machine
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lab, wsp

RUNS = os.path.expanduser('~/yz50-tts-runs')
BIG, FT_3D = f'{RUNS}/nat/big.pt', f'{RUNS}/nat/voice_distill_step00900.pt'
SHIP_3C, SHIP_3D = (f'{RUNS}/ckpt/tts_v3_voice_distill_step00900_{x}.pt' for x in ('a0.7_cfg2.0', 'a0.6_cfg1.5'))
ME_READ = f'{RUNS}/data/me_read'
WHISPER = 'mobiuslabsgmbh/faster-whisper-large-v3-turbo'
CFG_SCALE, TEMP, TOP_K, MAX_S = 1.5, 0.8, 80, 15

# ---------------------------------------------------------------- weights and recipes
class Weights:
    def __init__(s):
        load = lambda p: torch.load(p, map_location='cpu', weights_only=False, mmap=True)
        s.ck = load(BIG); s.pre, s.ft = s.ck['model'], load(FT_3D)['model']
        s.ship3c, s.ship3d = load(SHIP_3C)['model'], load(SHIP_3D)['model']
        s.ft3c = wsp.recover_ft(s.pre, s.ship3c, 0.7)
    def lerp(s, a): return wsp.lerp_merge(s.pre, s.ft, a)
    def layers(s, low, high, text, cb0, rest, mode='slerp'):
        return wsp.layerwise_merge(s.pre, s.ft, [low] * 6 + [high] * 6, text, cb0, rest, mode)
    def ramp(s): return s.layers(0.25, 0.8, 0.25, 0.25, 0.8)
    def ties(s, frac, w, dare=0.0): return wsp.ties_dare_merge(s.pre, [wsp.extract_delta(s.pre, s.ft)], [w], frac, dare)
    def anti_wsola(s, beta, start=None, project=True, noise=False):
        # start - beta * (ft_3d - ft_3c), after removing from it everything that points along the voice delta (ft_3d - big).
        # noise: the same, with a random direction of the same length in every tensor instead (is the direction what matters?)
        voice, wsola = wsp.extract_delta(s.pre, s.ft), wsp.extract_delta(s.ft3c, s.ft)
        if noise:
            g = torch.Generator().manual_seed(0)
            for k in wsp.keys(wsola):
                r = wsp.orthogonal_part(voice[k], torch.randn(wsola[k].shape, generator=g))
                wsola[k] = r * (wsp.norm(wsp.orthogonal_part(voice[k], wsola[k])) / wsp.norm(r))
            wsola['head.weight'] = wsola['wte.weight']
        return wsp.orthogonal_task_arith(start or s.ramp(), voice, wsola, 0.0, -beta, project_out=project)

MAIN = {                                                                         # step C
    'shipped_lerp_0.6': lambda w: w.lerp(0.6),
    'slerp_0.6':        lambda w: wsp.slerp_merge(w.pre, w.ft, 0.6),
    'layer_ramp_slerp': lambda w: w.ramp(),
    'cb_split_slerp':   lambda w: w.layers(0.6, 0.6, 0.3, 0.3, 0.85),
    'ties_top25':       lambda w: w.ties(0.25, 0.75),
    'anti_wsola_orth':  lambda w: w.anti_wsola(0.5),
}
REFS = {'ref_voice3c_lerp_0.7': lambda w: w.ship3c}                              # step C, not a candidate: did slowing the clones cost pauses?
MORE = {                                                                         # step B only
    'big (no voice)':       lambda w: w.pre,
    'ft_3d (raw)':          lambda w: w.ft,
    'ft_3c (recovered)':    lambda w: w.ft3c,
    'ft3c_lerp_0.6':        lambda w: wsp.lerp_merge(w.pre, w.ft3c, 0.6),
    **{f'lerp_{a}': (lambda w, a=a: w.lerp(a)) for a in (0.3, 0.45, 0.75, 0.9)},
    'slerp_0.75':           lambda w: wsp.slerp_merge(w.pre, w.ft, 0.75),
    'layer_ramp_lerp':      lambda w: w.layers(0.25, 0.8, 0.25, 0.25, 0.8, 'lerp'),
    'layer_ramp_reversed':  lambda w: w.layers(0.8, 0.25, 0.8, 0.8, 0.25),
    'blocks0-5_only_0.6':   lambda w: w.layers(0.6, 0, 0, 0, 0),
    'blocks6-11_only_0.6':  lambda w: w.layers(0, 0.6, 0, 0, 0),
    'emb_only_0.6':         lambda w: w.layers(0, 0, 0.6, 0.6, 0.6),
    'ties_top25_w1.0':      lambda w: w.ties(0.25, 1.0),
    'ties_top50_w0.75':     lambda w: w.ties(0.5, 0.75),
    'dare0.5_top25_w0.75':  lambda w: w.ties(0.25, 0.75, 0.5),
    'anti_wsola_orth_b0.25': lambda w: w.anti_wsola(0.25),
    'anti_wsola_raw_b0.5':  lambda w: w.anti_wsola(0.5, project=False),
    'ramp_random_orth_b0.5': lambda w: w.anti_wsola(0.5, noise=True),
    'lerp0.6_anti_wsola_b0.3': lambda w: w.anti_wsola(0.3, start=w.lerp(0.6)),
}

# ---------------------------------------------------------------- A: diagnostics
def step_a(w):
    out = dict(big_vs_ft3d=wsp.checkpoint_diagnostics(w.pre, w.ft),
               ft3c_vs_ft3d=wsp.checkpoint_diagnostics(w.ft3c, w.ft, origin=w.pre, profile=False))
    # is the recovery formula right? v3's own raw fine-tune is on disk, so solve it back out of v3 and compare
    err = wsp.checkpoint_diagnostics(w.ft, wsp.recover_ft(w.pre, w.ship3d, 0.6), origin=w.pre, profile=False)
    out['recovery_check_ft3d'] = {g: dict(error_over_delta=r['rel_delta'], delta_cos=r['delta_cos']) for g, r in err.items()}
    lerp = w.lerp(0.6)
    out['lerp_0.6_equals_shipped_v3'] = all(torch.equal(lerp[k].bfloat16(), w.ship3d[k]) for k in lerp)
    return out

# ---------------------------------------------------------------- B: NLL on the validation readings
class ValNLL:
    """lab.train's evaluate() with docmask, one reading at a time instead of packed rows, so readings can be paired."""
    def __init__(s, cfg):
        s.model = lab.FlatLM(dict(cfg, dropout=0.0, docmask=False)).eval()
        s.seqs = [torch.from_numpy(lab.flat_seq(h, c)) for h, c in lab.load_samples([f'{ME_READ}/val.npz'], lab.N_CB_ALL)]
    @torch.no_grad()
    def __call__(s, sd):
        s.model.load_state_dict({k: v.float() for k, v in sd.items()})
        per, cnt = [], []
        for q in s.seqs:
            y = q[1:].clone(); y[(y < lab.AUDIO_BASE) & (y != lab.EOS)] = -100
            _, p, c = s.model.loss(q[None, :-1], y[None], restricted=True); per.append(p); cnt.append(c)
        per, cnt = torch.stack(per), torch.stack(cnt); bits = lab.FRAME_RATE / math.log(2)
        cb = (per.sum(0) / cnt.sum(0)).tolist()
        return dict(val_bits_per_s=sum(cb) * bits, val_cb=cb, per_reading=((per / cnt).sum(1) * bits).tolist())

# ---------------------------------------------------------------- C: pick25
def pick25():
    from huggingface_hub import hf_hub_download
    p = hf_hub_download('freyavoice/freya-tr-eval', 'freya_tr_eval.jsonl', repo_type='dataset')
    return [json.loads(l)['text'] for i, l in enumerate(open(p, encoding='utf-8')) if i % 20 == 0]

def load_v3():
    # by file, as tts.py does: src/ must stay off sys.path, its numbers.py would hide Python's own `numbers` (NumPy needs it)
    import importlib.util
    spec = importlib.util.spec_from_file_location('model_v3', os.path.join(os.path.dirname(HERE), 'src', 'model_v3.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

_model = {}
def generate(job):
    # runs in a worker process: the app's fast path (V3_FAST=1), 8-bit blocks and batched guidance
    path, text, seed = job
    v3 = load_v3()
    if path not in _model:
        _model.clear(); torch.set_num_threads(1)
        ck = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        m = v3.FlatLM(dict(ck['cfg'], dropout=0.0)).eval(); m.load_state_dict(ck['model']); v3.to_int8(m); _model[path] = m
    prompt = [lab.BOS, lab.ME] + lab.encode_text(text) + [lab.SEP]
    t0 = time.time()
    codes = v3.generate_fast(_model[path], prompt, int(MAX_S * lab.FRAME_RATE), TEMP, TOP_K, torch.Generator().manual_seed(seed), CFG_SCALE)
    return codes.astype(np.int16), time.time() - t0

def make_judge():
    import voice_lab, torch.nn.functional as F
    from transformers import MimiModel, AutoFeatureExtractor, WavLMForXVector
    from faster_whisper import WhisperModel
    class Judge(voice_lab.Judge):                                                # its decode / transcribe / embed, without its sentence lists
        def __init__(s):
            s.dev = 'cpu'; torch.set_num_threads(os.cpu_count())
            s.mimi = MimiModel.from_pretrained('kyutai/mimi').eval()
            s.judge = WhisperModel(WHISPER, device='cpu', compute_type='int8')
            s.fe = AutoFeatureExtractor.from_pretrained('microsoft/wavlm-base-plus-sv')
            s.sv = WavLMForXVector.from_pretrained('microsoft/wavlm-base-plus-sv').eval()
            s.ref = F.normalize(s.embed(s.clips(f'{ME_READ}/train_read.npz', 40)).mean(0), dim=-1)
    return Judge()

def judge_clip(j, codes, text, asr=True):
    from jiwer import process_words, process_characters
    from naturalness import prosody
    wav = j.decode(codes); chars = len(lab.norm_text(text))
    r = dict(text=text, frames=len(codes), no_eos=len(codes) >= int(MAX_S * lab.FRAME_RATE) - 1, sim=float(j.embed([wav])[0] @ j.ref))
    r.update(dict(pauses=0, pause_s=0.0, dur_s=len(wav) / lab.SR, pitch_sd_st=0.0, pitch_move_st=0.0), **prosody(wav, chars))   # defaults: silent clip
    r.update(chars=chars, commas=len(re.findall(r'[,;:.!?](?=\s)', text)))
    if asr:
        ref, hyp = lab.normalize_tr(text), lab.normalize_tr(j.transcribe(wav)) or '-'
        a, c = process_words(ref, hyp), process_characters(ref, hyp)
        r.update(hyp=hyp, w_err=a.substitutions + a.deletions + a.insertions, w_n=len(ref.split()),
                 c_err=c.substitutions + c.deletions + c.insertions, c_n=len(ref))
    return r, wav

METRICS = {                                                                      # each from the list of clips, so a bootstrap can resample clips
    'wer': lambda R: sum(r['w_err'] for r in R) / sum(r['w_n'] for r in R),
    'cer': lambda R: sum(r['c_err'] for r in R) / sum(r['c_n'] for r in R),
    'sim': lambda R: np.mean([r['sim'] for r in R]),
    'chars_per_s': lambda R: sum(r['chars'] for r in R) / sum(r['dur_s'] for r in R),
    'pauses': lambda R: np.mean([r['pauses'] for r in R]),                       # per sentence, silences of 150 ms or more
    'pause_s': lambda R: np.mean([r['pause_s'] for r in R]),
    'pitch_sd_st': lambda R: np.mean([r['pitch_sd_st'] for r in R]),
    'pitch_move_st': lambda R: np.mean([r['pitch_move_st'] for r in R]),
}
def summary(R, control=None, n_boot=2000):
    use = [m for m in METRICS if 'w_err' in R[0] or m not in ('wer', 'cer')]
    out = {m: float(METRICS[m](R)) for m in use}; out.update(n=len(R), no_eos=sum(r['no_eos'] for r in R))
    if control and control is not R:
        # paired bootstrap over sentences (all seeds of a sentence move together): 95% interval of recipe - control
        g, T = np.random.default_rng(0), sorted({r['text'] for r in R})
        A, B = ({t: [r for r in X if r['text'] == t] for t in T} for X in (R, control))
        diff = {m: [] for m in use}
        for _ in range(n_boot):
            ts = g.choice(len(T), len(T))
            ra, rb = ([r for i in ts for r in X[T[i]]] for X in (A, B))
            for m in use: diff[m].append(METRICS[m](ra) - METRICS[m](rb))
        out['vs_control'] = {m: dict(diff=out[m] - float(METRICS[m](control)), ci95=np.percentile(d, [2.5, 97.5]).tolist()) for m, d in diff.items()}
    return out

# ---------------------------------------------------------------- main
def tidy(x):
    if isinstance(x, dict): return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [tidy(v) for v in x]
    return float(f'{x:.5g}') if isinstance(x, (float, np.floating)) else x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', nargs='+', default=['A', 'B', 'C']); ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--workers', type=int, default=4); ap.add_argument('--results', default=f'{HERE}/wsp_s1_results.json')
    ap.add_argument('--out', default=f'{os.path.dirname(HERE)}/runs/wsp', help='merged checkpoints, codes and wavs (not committed)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(os.cpu_count())
    res = json.load(open(a.results)) if os.path.exists(a.results) else {}
    def keep():
        json.dump(tidy(res), open(a.results + '.part', 'w'), indent=1, ensure_ascii=False); os.replace(a.results + '.part', a.results)
    w = Weights()

    if 'A' in a.steps:
        t0 = time.time(); res['A_diagnostics'] = d = step_a(w); d['seconds'] = time.time() - t0; keep()
        print('--- big -> ft_3d (the voice delta)\n' + wsp.format_diagnostics(d['big_vs_ft3d'], detail=True))
        print('\n--- ft_3c -> ft_3d; delta_cos and the rel_ columns are measured from big\n' +
              wsp.format_diagnostics(d['ft3c_vs_ft3d'], ['rel', 'rel_base', 'rel_ft', 'rel_delta', 'delta_cos', 'energy'], detail=True))
        print('\nrecovery check:', {g: tidy(r) for g, r in d['recovery_check_ft3d'].items() if g.count('.') < 2 and 'block' not in g})
        print('lerp 0.6 equals the shipped v3 file:', d['lerp_0.6_equals_shipped_v3'], f"| {d['seconds']:.1f} s", flush=True)

    if 'B' in a.steps:
        nll, out = ValNLL(w.ck['cfg']), res.setdefault('B_val_nll', {})
        for name, make in {**MAIN, **REFS, **MORE}.items():
            if name in out: continue
            t0 = time.time(); out[name] = nll(make(w)); keep()
            print(f"{name:24s} {out[name]['val_bits_per_s']:7.1f} bits/s | " + ' '.join(f'{x:.2f}' for x in out[name]['val_cb']) + f' | {time.time() - t0:.0f} s', flush=True)
        base = np.array(out['shipped_lerp_0.6']['per_reading'])
        for r in out.values():                                                   # paired over the 13 readings
            d = np.array(r['per_reading']) - base; r['vs_shipped'] = dict(mean=float(d.mean()), se=float(d.std(ddof=1) / len(d) ** 0.5))
        keep(); del nll

    if 'C' in a.steps:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor                       # unlike mp.Pool, raises if a worker dies instead of respawning it
        texts, recipes = pick25(), {**MAIN, **REFS}
        jobs, where = [], []
        for name, make in recipes.items():
            path = f'{a.out}/{name}.pt'
            if not os.path.exists(path): wsp.save_merged(w.ck, make(w), path, dict(recipe=name, cfg_scale=CFG_SCALE, src='exp/wsp_lab.py'))
            for sd, (i, t) in itertools.product(a.seeds, enumerate(texts)):
                f = f'{a.out}/codes/{name}_s{sd}_{i:02d}.npy'
                if not os.path.exists(f): jobs.append((path, t, sd)); where.append(f)
        del w                                                                    # 8 GB machine: free the weights before the workers and judges load
        os.makedirs(f'{a.out}/codes', exist_ok=True); os.makedirs(f'{a.out}/wav', exist_ok=True)
        if jobs:
            t0, sec = time.time(), 0
            with ProcessPoolExecutor(a.workers, mp.get_context('spawn')) as pool:
                for n, (f, (codes, dt)) in enumerate(zip(where, pool.map(generate, jobs))):
                    np.save(f, codes); sec += len(codes) / lab.FRAME_RATE
                    if n % 25 == 24: print(f'generated {n + 1}/{len(jobs)} | {sec:.0f} s of audio in {time.time() - t0:.0f} s', flush=True)
        j, old = make_judge(), res.get('C_pick25', {}); C = res['C_pick25'] = dict(settings=dict(cfg_scale=CFG_SCALE, temp=TEMP, top_k=TOP_K, seeds=a.seeds, whisper=WHISPER, sampler='generate_fast, int8 blocks'))
        itos = {lab.CHAR_BASE + i: c for i, c in enumerate(lab.CHARS)}
        real = [judge_clip(j, c, ''.join(itos.get(int(x), '') for x in h[2:-1]), asr=False)[0] for h, c in lab.load_samples([f'{ME_READ}/val.npz'], lab.N_CB_ALL)]
        C['real_val_readings_mimi8'] = summary(real)                             # other sentences, so pauses and pace are a guide, not a target
        clips = {}
        for name in recipes:
            have, t0 = {(r['seed'], r['text']): r for r in old.get(name, {}).get('clips', [])}, time.time(); clips[name] = []   # judged already
            for sd, (i, t) in itertools.product(a.seeds, enumerate(texts)):
                if (sd, t) in have: clips[name].append(have[sd, t]); continue
                r, wav = judge_clip(j, np.load(f'{a.out}/codes/{name}_s{sd}_{i:02d}.npy'), t); r['seed'] = sd; clips[name].append(r)
                lab.save_wav(f'{a.out}/wav/{name}_s{sd}_{i:02d}.wav', wav)
            by_seed = {sd: {m: float(METRICS[m]([r for r in clips[name] if r['seed'] == sd])) for m in ('wer', 'cer', 'sim', 'pauses', 'chars_per_s')} for sd in a.seeds}
            C[name] = dict(summary(clips[name], clips['shipped_lerp_0.6']), by_seed=by_seed, clips=clips[name])
            res['C_pick25'] = {**old, **C}; keep()                               # a stopped rerun keeps the recipes it has not reached
            s = C[name]; print(f"{name:22s} WER {s['wer']:6.1%} CER {s['cer']:6.1%} sim {s['sim']:.3f} {s['chars_per_s']:.1f} chars/s "
                               f"pauses {s['pauses']:.2f} ({s['pause_s']:.2f} s) pitch sd {s['pitch_sd_st']:.2f} | {time.time() - t0:.0f} s", flush=True)
        print('real readings (Mimi):', tidy(C['real_val_readings_mimi8']))

if __name__ == '__main__': main()
