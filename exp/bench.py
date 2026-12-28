# One benchmark for every v3/v4 checkpoint and sampler setting, on Freya-TR-Eval with Freya's protocol:
# speech -> 8 kHz -> 16 kHz -> faster-whisper (Turkish, beam 5) -> WER/CER, plus voice similarity, prosody and speed.
#
#   python exp/bench.py --ckpt v3.pt --split pick25 --fast --workers 4 --me_read .../train_read.npz --out exp/bench.json \
#       --config "base:cfg_scale=1.5" --config "A:cfg_cb0=2.0,cfg_scale=1.0"
#
# Splits: pick = every 5th sentence (99), the only ones to tune on; pick25 = every 20th (a subset of pick).
# held (the other 396) and full (all 495) are for final numbers only and need --allow_held.
# Two word error rates: wer_legacy uses lab.normalize_tr, like every number in RESULTS.md; wer reads 10.000 as "on bin".
# --me_raw FOLDER (real recordings of the voice, wav) adds timbre_z: 11-band spectrum against them, about 1 = like the speaker (exp/timbre.py).
# Every sentence has its own random seed on CPU, so a result does not depend on --workers and settings can be compared in pairs.
import os, sys, re, json, time, argparse, subprocess
import importlib.util
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SPLITS = ('pick25', 'pick', 'held', 'full')
SAMPLER = dict(cfg_scale=float, cfg_cb0=float, min_p=float, rep_penalty=float, rep_window=int, temp=float, top_k=int)
PROSODY = ('pauses', 'chars_per_s', 'pitch_sd_st', 'pitch_move_st', 'voiced')

def load_v3():
    # by path: src/ also holds numbers.py, which would hide Python's own numbers module if src/ were on sys.path
    spec = importlib.util.spec_from_file_location('model_v3', os.path.join(HERE, '..', 'src', 'model_v3.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

# ---------------------------------------------------------------- sentences and text
def check_split(split, allow_held):
    if split not in SPLITS: raise ValueError(f'unknown split {split}, choose from {SPLITS}')
    if split in ('held', 'full') and not allow_held:
        raise PermissionError(f'--split {split} contains the held-out sentences: final numbers only, never for tuning. Pass --allow_held to run it.')

def select(items, split, allow_held=False):
    # returns [(index in the file, item)]
    check_split(split, allow_held)
    it = list(enumerate(items))
    return {'pick25': it[::20], 'pick': it[::5], 'held': [x for x in it if x[0] % 5], 'full': it}[split]

def load_items():
    from huggingface_hub import hf_hub_download
    get = lambda **k: hf_hub_download('freyavoice/freya-tr-eval', 'freya_tr_eval.jsonl', repo_type='dataset', **k)
    try: p = get(local_files_only=True)
    except Exception: p = get()
    return [json.loads(l) for l in open(p, encoding='utf-8')]

_THOUSANDS = re.compile(r'(?<![\d.,])[1-9]\d{0,2}(?:\.\d{3})+(?!\.?\d)')
def normalize_tr_fixed(text):
    # lab.normalize_tr turns "10.000" into "on sıfır" (10, then 000). In Turkish the dot groups thousands: read it as 10000.
    # Dates (02.09.2024), times (12.30) and 0.500 do not have that shape and stay as they were.
    import lab
    return lab.normalize_tr(_THOUSANDS.sub(lambda m: m.group(0).replace('.', ''), text))

def word_errors(ref, hyp):
    # (number of errors, number of reference words, ["said wrong -> heard", "-missing", "+extra"])
    import jiwer
    o = jiwer.process_words(ref, hyp); r, h, ops = o.references[0], o.hypotheses[0], []
    for a in o.alignments[0]:
        R, H = ' '.join(r[a.ref_start_idx:a.ref_end_idx]), ' '.join(h[a.hyp_start_idx:a.hyp_end_idx])
        if a.type == 'substitute': ops.append(f'{R} -> {H}')
        elif a.type == 'delete': ops.append(f'-{R}')
        elif a.type == 'insert': ops.append(f'+{H}')
    return o.substitutions + o.deletions + o.insertions, len(r), ops

def parse_config(s, base):
    # "name:cfg_cb0=2.0,cfg_scale=1.0" on top of the command-line defaults
    name, _, kv = s.partition(':')
    c = dict(base)
    for p in filter(None, (x.strip() for x in kv.split(','))):
        k, eq, v = p.partition('=')
        if k not in SAMPLER or not eq: raise ValueError(f'bad setting "{p}" in --config, known: {", ".join(SAMPLER)}')
        c[k] = None if k == 'cfg_cb0' and v == 'None' else SAMPLER[k](v)
    return name.strip(), c

# ---------------------------------------------------------------- generation
def load_ckpt(path):
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=True)
    return dict(ck['cfg'], dropout=0.0), {k: v.float() for k, v in ck['model'].items()}, ck.get('cfg_scale')

def split_sampler(c):
    c = dict(c); return c.pop('temp'), c.pop('top_k'), c.pop('cfg_scale'), c

W = {}                                            # what each worker process holds
def init_worker(ckpt, fast, threads, tag):
    import torch
    from transformers import MimiModel
    torch.set_num_threads(threads)
    v3 = load_v3(); cfg, sd, _ = load_ckpt(ckpt)
    m = v3.FlatLM(cfg).eval(); m.load_state_dict(sd)
    if fast: v3.to_int8(m)
    W.update(v3=v3, model=m, fast=fast, tag=tag, mimi=MimiModel.from_pretrained('kyutai/mimi').eval())

def decode(mimi, codes, dev='cpu'):
    import torch, lab
    if len(codes) < 2: return np.zeros(lab.SR // 10, np.float32)
    with torch.no_grad():
        return mimi.decode(torch.tensor(np.asarray(codes).T[None].astype(np.int64), device=dev)).audio_values[0, 0].float().cpu().numpy()

def run_job(job):
    import torch, lab
    key, text, c, seed = job
    temp, top_k, g, extra = split_sampler(c)
    prompt = [lab.BOS, W['tag']] + lab.encode_text(text) + [lab.SEP]
    gen, n = torch.Generator().manual_seed(seed), int(15 * lab.FRAME_RATE)
    t0 = time.time()
    if W['fast']: codes = W['v3'].generate_fast(W['model'], prompt, n, temp, top_k, gen, g, **extra)
    else: codes = W['model'].generate([prompt], n, temp, top_k, gen, g, **extra)[0]
    return key, len(codes), time.time() - t0, decode(W['mimi'], codes)

def synth_cpu(a, sel, configs):
    # {(config, seed): [(frames, seconds to generate, audio)]}; every worker has its own model
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    # settings take turns on each sentence, so a machine that slows down during the run does not favour one of them in gen_rtf
    jobs = [((name, sd, j), it['text'], c, sd * 100003 + i) for sd in a.seeds for j, (i, it) in enumerate(sel) for name, c in configs]
    out = {(name, sd): [None] * len(sel) for name, _ in configs for sd in a.seeds}
    threads = max(1, (os.cpu_count() or 1) // a.workers); t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp.get_context('spawn'), init_worker, (a.ckpt, a.fast, threads, a.tag)) as ex:
        for k, f in enumerate(as_completed([ex.submit(run_job, j) for j in jobs]), 1):
            (name, sd, j), n, sec, wav = f.result(); out[name, sd][j] = (n, sec, wav)
            if k % 10 == 0 or k == len(jobs): print(f'  spoken {k}/{len(jobs)}, {time.time() - t0:.0f}s', flush=True)
    return out

def synth_cuda(a, sel, configs):
    # the batched path of exp/voice_lab.py: one generator per run, so numbers match the older ones
    import torch, lab
    from transformers import MimiModel
    cfg, sd_, _ = load_ckpt(a.ckpt); m = lab.build_model(cfg).to(a.device).eval(); m.load_state_dict(sd_)
    mimi, out, items = MimiModel.from_pretrained('kyutai/mimi').to(a.device).eval(), {}, [it for _, it in sel]
    for name, c in configs:
        temp, top_k, g, extra = split_sampler(c)
        if not hasattr(m, 'generate_padded'):                             # frame models only know cfg_scale
            if extra['cfg_cb0'] is not None or extra['min_p'] or extra['rep_penalty'] != 1.0: raise SystemExit('cfg_cb0, min_p and rep_penalty need a flat model')
            extra = {}
        for sd in a.seeds:
            t0 = time.time()
            codes = lab.generate_all(m, items, a.tag, temp, top_k, torch.Generator(device=a.device).manual_seed(sd), g, a.device, batch=a.batch, **extra)
            sec = (time.time() - t0) / len(items)
            out[name, sd] = [(len(cd), sec, decode(mimi, cd, a.device)) for cd in codes]
    del m, mimi; torch.cuda.empty_cache()
    return out

# ---------------------------------------------------------------- judges
def load_utmos(dev, mode):
    # auto: only a copy that is already on disk, nothing is downloaded. Returns None when there is none
    import torch
    if mode == 'off': return None
    d = os.path.join(torch.hub.get_dir(), 'tarepan_SpeechMOS_v1.2.0')
    try:
        if mode == 'download': return torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True).to(dev).eval()
        ck = os.path.join(torch.hub.get_dir(), 'checkpoints')
        if os.path.isdir(d) and os.path.isdir(ck) and any('utmos' in f for f in os.listdir(ck)):
            return torch.hub.load(d, 'utmos22_strong', source='local').to(dev).eval()
        print('UTMOS not cached, utmos = None', flush=True)
    except Exception as e: print('UTMOS not available:', repr(e)[:200], flush=True)
    return None

class Judge:
    def __init__(s, a):
        import lab
        from faster_whisper import WhisperModel
        s.dev = a.device
        if s.dev == 'cuda': lab.preload_cuda_libs()
        s.asr = WhisperModel(a.whisper, device=s.dev, compute_type='float16' if s.dev == 'cuda' else 'int8', cpu_threads=os.cpu_count() or 4)
        s.utmos = load_utmos(s.dev, a.utmos)
        s.ref = s.timbre = None
        if a.me_raw:
            import timbre
            s.timbre = timbre.load_reference(a.me_raw)
            if s.timbre is None: raise SystemExit(f'--me_raw {a.me_raw}: no .wav files')
        if a.me_read and os.path.exists(a.me_read):
            import torch.nn.functional as F
            from transformers import AutoFeatureExtractor, WavLMForXVector, MimiModel
            s.fe = AutoFeatureExtractor.from_pretrained('microsoft/wavlm-base-plus-sv')
            s.sv = WavLMForXVector.from_pretrained('microsoft/wavlm-base-plus-sv').to(s.dev).eval()
            mimi = MimiModel.from_pretrained('kyutai/mimi').to(s.dev).eval()
            smp = lab.load_samples([a.me_read], lab.N_CB_ALL)             # the same 40 readings as voice_lab.Judge
            clips = [decode(mimi, smp[k][1], s.dev) for k in np.linspace(0, len(smp) - 1, min(40, len(smp))).astype(int)]
            s.ref = F.normalize(s.embed(clips).mean(0), dim=-1)
        else: print('no --me_read file, sim = None', flush=True)
    def embed(s, wavs):
        import torch, torch.nn.functional as F
        from scipy.signal import resample_poly
        x, out = [resample_poly(w, 2, 3).astype(np.float32) for w in wavs], []
        with torch.no_grad():
            for i in range(0, len(x), 16):                                # batches of 16 like voice_lab, padding shifts the scores a little
                inp = s.fe(x[i:i + 16], sampling_rate=16000, return_tensors='pt', padding=True).to(s.dev)
                out.append(F.normalize(s.sv(**inp).embeddings, dim=-1).float().cpu())
        return torch.cat(out)
    def hear(s, w):
        from scipy.signal import resample_poly
        a8 = resample_poly(w.astype(np.float32), 1, 3)                    # 24k -> 8k -> 16k, as in lab.Scorer.transcribe
        segs, _ = s.asr.transcribe(resample_poly(a8, 2, 1).astype(np.float32), language='tr', beam_size=5)
        return ' '.join(x.text for x in segs).strip()
    def mos(s, w):
        import torch
        from scipy.signal import resample_poly
        if s.utmos is None: return None
        with torch.no_grad(): return float(s.utmos(torch.tensor(resample_poly(w, 2, 3).astype(np.float32), device=s.dev)[None], 16000))
    def rows(s, sel, spoken, seed):
        import lab, jiwer, timbre
        from naturalness import prosody
        sims = (s.embed([x[2] for x in spoken]) @ s.ref).tolist() if s.ref is not None else [None] * len(sel)
        out = []
        for (i, it), (n, sec, w), sim in zip(sel, spoken, sims):
            heard = s.hear(w)
            ref, hyp = normalize_tr_fixed(it['text']), normalize_tr_fixed(heard) or '-'
            rl, hl = lab.normalize_tr(it['text']), lab.normalize_tr(heard) or '-'
            e, nw, ops = word_errors(ref, hyp); el, nl, _ = word_errors(rl, hl)
            p = prosody(w, len(lab.norm_text(it['text'])))
            tz = timbre.timbre_z(w, lab.SR, s.timbre) if s.timbre is not None else None
            out.append(dict(idx=i, seed=seed, text=it['text'], heard=heard, ref=ref, hyp=hyp, ref_legacy=rl, hyp_legacy=hl,
                            word_err=e, words=nw, word_err_legacy=el, words_legacy=nl, errors=ops, cer=float(jiwer.cer(ref, hyp)), sim=sim, utmos=s.mos(w),
                            frames=n, no_eos=n >= int(15 * lab.FRAME_RATE) - 1, gen_s=sec, wav_s=len(w) / lab.SR, timbre=tz, **{k: p.get(k) for k in PROSODY}))
        return out

# ---------------------------------------------------------------- summary
def summarize(rows):
    import jiwer, lab
    def mean(k):
        v = [r[k] for r in rows if r[k] is not None and np.isfinite(r[k])]
        return float(np.mean(v)) if v else None
    col = lambda k: [r[k] for r in rows]
    speech = sum(r['frames'] for r in rows) / lab.FRAME_RATE
    tz = [r['timbre'] for r in rows if r.get('timbre')]
    if tz:
        import timbre; tz = timbre.average(tz)
    return dict(tz or {}, n=len(rows), wer=float(jiwer.wer(col('ref'), col('hyp'))), wer_legacy=float(jiwer.wer(col('ref_legacy'), col('hyp_legacy'))),
                cer=float(jiwer.cer(col('ref'), col('hyp'))), cer_legacy=float(jiwer.cer(col('ref_legacy'), col('hyp_legacy'))),
                word_err=sum(col('word_err')), words=sum(col('words')), sim=mean('sim'), utmos=mean('utmos'), **{k: mean(k) for k in PROSODY},
                chars_per_s_pooled=sum(len(r['text']) for r in rows) / max(1e-6, sum(col('wav_s'))),      # voice_lab's definition (whole clip, all sentences together)
                no_eos=sum(col('no_eos')), gen_rtf=sum(col('gen_s')) / max(1e-6, speech), mean_len_s=speech / len(rows))

def wer_delta(rows, base, n=10000):
    # WER minus the first setting's WER, with a 95% interval from resampling whole sentences (all seeds of one stay together)
    ids = sorted({r['idx'] for r in rows})
    tot = lambda rs, k: np.array([sum(r[k] for r in rs if r['idx'] == i) for i in ids], float)
    d, w = tot(rows, 'word_err') - tot(base, 'word_err'), tot(rows, 'words')
    s = np.random.default_rng(0).integers(0, len(ids), (n, len(ids))); b = d[s].sum(1) / w[s].sum(1)
    return dict(wer=float(d.sum() / w.sum()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))

def table(res):
    cols = ['wer', 'wer_legacy', 'cer', 'sim', 'utmos', 'pauses', 'chars_per_s', 'pitch_sd_st', 'pitch_move_st', 'voiced', 'no_eos', 'gen_rtf']
    if any('timbre_z' in r['summary'] for r in res.values()): cols.append('timbre_z')
    f = lambda k, v: '-' if v is None else f'{v:.2%}' if k in ('wer', 'wer_legacy', 'cer') else str(v) if isinstance(v, int) else f'{v:.3f}'
    lines = ['| config | ' + ' | '.join(cols) + ' |', '|' + ' --- |' * (len(cols) + 1)]
    return '\n'.join(lines + [f'| {n} | ' + ' | '.join(f(k, r['summary'].get(k)) for k in cols) + ' |' for n, r in res.items()])

def save_json(path, d):
    json.dump(d, open(path + '.part', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); os.replace(path + '.part', path)

def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--out', required=True, help='result JSON (summary and every sentence)')
    ap.add_argument('--split', choices=SPLITS, default='pick25'); ap.add_argument('--allow_held', action='store_true')
    ap.add_argument('--limit', type=int, help='only the first N sentences of the split (smoke test)')
    ap.add_argument('--config', action='append', default=[], help='name:key=value,... (repeatable); keys: ' + ', '.join(SAMPLER))
    ap.add_argument('--cfg_scale', type=float, help="default: the checkpoint's own"); ap.add_argument('--cfg_cb0', type=float)
    ap.add_argument('--min_p', type=float, default=0.0); ap.add_argument('--rep_penalty', type=float, default=1.0)
    ap.add_argument('--rep_window', type=int, default=24)
    ap.add_argument('--temp', type=float, default=0.8); ap.add_argument('--top_k', type=int, default=80)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0]); ap.add_argument('--tag', type=int, default=6, help='voice token: 6 = Alperen, 4 male, 5 female')
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cpu'); ap.add_argument('--batch', type=int, default=48)
    ap.add_argument('--workers', type=int, default=4); ap.add_argument('--fast', action='store_true', help='8-bit blocks + generate_fast (CPU)')
    ap.add_argument('--whisper', help='default: large-v3 on CUDA, large-v3-turbo on CPU')
    ap.add_argument('--me_read', help='train_read.npz of the real readings, for sim')
    ap.add_argument('--me_raw', help='folder of real recordings of the voice (wav), for timbre_z')
    ap.add_argument('--utmos', choices=('auto', 'off', 'download'), default='auto')
    ap.add_argument('--offline', action='store_true', help='never ask the Hugging Face hub, cached files only')
    ap.add_argument('--save_wav', help='folder for the generated clips')
    a = ap.parse_args(argv)
    try: check_split(a.split, a.allow_held)
    except PermissionError as e: ap.error(str(e))
    if a.fast and a.device == 'cuda': ap.error('--fast is the CPU path')
    if a.workers < 1: ap.error('--workers must be at least 1')
    a.whisper = a.whisper or ('large-v3' if a.device == 'cuda' else 'mobiuslabsgmbh/faster-whisper-large-v3-turbo')
    return a

def main(argv=None):
    a = parse_args(argv)
    if a.offline: os.environ['HF_HUB_OFFLINE'] = '1'                      # before huggingface_hub is imported; workers inherit it
    import lab
    sel = select(load_items(), a.split, a.allow_held)[:a.limit]
    scale = a.cfg_scale
    if scale is None: scale = load_ckpt(a.ckpt)[2] or 1.0
    base = dict(cfg_scale=scale, cfg_cb0=a.cfg_cb0, min_p=a.min_p, rep_penalty=a.rep_penalty, rep_window=a.rep_window, temp=a.temp, top_k=a.top_k)
    configs = [parse_config(s, base) for s in a.config] or [('default', base)]
    if len({n for n, _ in configs}) != len(configs): raise SystemExit('--config names must differ')
    commit = subprocess.run(['git', 'describe', '--always', '--dirty'], cwd=HERE, capture_output=True, text=True).stdout.strip()
    meta = dict(ckpt=os.path.basename(a.ckpt), split=a.split, n_sent=len(sel), seeds=a.seeds, device=a.device, fast=a.fast, workers=a.workers,
                whisper=a.whisper, tag=a.tag, commit=commit, date=time.strftime('%Y-%m-%d %H:%M'))
    print(f'{len(sel)} sentences ({a.split}) x {len(configs)} settings x {len(a.seeds)} seeds', flush=True)
    t0 = time.time()
    spoken = (synth_cuda if a.device == 'cuda' else synth_cpu)(a, sel, configs)
    meta['gen_wall_s'] = time.time() - t0
    judge, res, first = Judge(a), {}, None                                # after the workers are gone, so memory holds one set of models
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for name, c in configs:
        rows = [r for sd in a.seeds for r in judge.rows(sel, spoken[name, sd], sd)]
        first = first or rows
        res[name] = dict(config=c, summary=summarize(rows), delta_vs_first=wer_delta(rows, first), sentences=rows)
        if a.save_wav:
            os.makedirs(a.save_wav, exist_ok=True)
            for sd in a.seeds:
                for (i, _), x in zip(sel, spoken[name, sd]): lab.save_wav(f'{a.save_wav}/{name}_s{sd}_{i:03d}.wav', x[2])
        save_json(a.out, dict(meta=meta, results=res))
        q = res[name]['summary']; print(f"[{name}] WER {q['wer']:.2%} (legacy {q['wer_legacy']:.2%}) CER {q['cer']:.2%}, {time.time() - t0:.0f}s", flush=True)
    meta['total_s'] = time.time() - t0; save_json(a.out, dict(meta=meta, results=res))
    print('\n' + table(res))
    for n, r in list(res.items())[1:]:
        d = r['delta_vs_first']; print(f"{n}: WER {d['wer']:+.2%} vs {configs[0][0]}, 95% interval {d['lo']:+.2%} to {d['hi']:+.2%}")
    return res

if __name__ == '__main__':
    main()
