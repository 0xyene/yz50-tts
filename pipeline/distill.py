# Distillation: a bigger model speaks new sentences in Alperen's voice, the good clips become training tokens (tag ME).
#
#   python -m pipeline.distill --me /content/drive/MyDrive/yz50-demo-day/tokens/me_read --out .../tokens/me_distill --n 100
#
# Why: v1 has 15 minutes of clean speech in this voice. Its validation loss is best at step 200-300 and only gets worse after,
# while voice similarity keeps rising until step 900. More sentences in the same voice should let it learn the voice without
# forgetting how to speak clearly.
#
# --me      folder with the raw recordings (metadata.jsonl + *.wav, best quality), or tokens/me_read (train_read.npz, decoded by Mimi)
# --teacher voxcpm2 (Apache-2.0, also made the pretraining data) or xtts (non-commercial licence)
# --lora    a VoxCPM2 LoRA trained on the recordings, see --prep_lora
# Every clip must pass: Whisper reads back the same sentence, the voice is as close to Alperen as their own recordings are to
# each other, normal speaking rate. A failed sentence is tried again with a new seed.
import os, re, json, time, glob, argparse, collections, tempfile, zlib
import numpy as np, soundfile as sf
from pipeline.core import *

# ---------------------------------------------------------------- the real voice
def load_me(path, mimi=None):
    # -> [(id, text, audio)]; the me_read validation sentences are left out, as in recorder/prep_read.py
    meta = f'{path}/metadata.jsonl'
    if os.path.exists(meta):
        rows = [json.loads(l) for l in open(meta, encoding='utf-8')]
        src = {s['id']: s for s in json.load(open(f'{path}/sentences.json', encoding='utf-8'))}
        out = []
        for r in rows:
            x = trim(load_audio(f"{path}/{r['id']}.wav")[int(0.15 * SR):])         # the first 0.15 s holds the key click
            if x is not None: out.append((r['id'], src[r['id']]['text'], level(x)))
        val = {i for i, _, _ in [c for c in out if src[c[0]]['src'] != 'own'][10::20]}
        return [c for c in out if c[0] not in val], [src[i]['text'] for i in val]
    clips = read_shard(f'{path}/train_read.npz')
    val = [t for _, t, _ in read_shard(f'{path}/val.npz')]
    return [(f'read_{i:04d}', t, mimi.decode(c)) for i, (_, t, c) in enumerate(clips)], val

class Voice:
    # centre of the real recordings, and how close a real recording usually is to it
    def __init__(s, clips, speaker, margin=0.01):
        s.speaker = speaker
        E = np.stack([speaker(x) for _, _, x in clips]); s.E = E
        S = E.sum(0); loo = S[None] - E; loo /= np.linalg.norm(loo, axis=1, keepdims=True)
        s.real = (E * loo).sum(1); s.centre = S / np.linalg.norm(S)
        # short clips always score lower, so the limit depends on length: the real recordings are cut to each length and scored
        s.lens, s.mins = [], []
        for d in (1.5, 2.0, 3.0, 4.5):
            cut = [x[(len(x) - int(d * SR)) // 2:][:int(d * SR)] for _, _, x in clips if len(x) >= d * SR]
            if len(cut) < 10: continue
            s.lens.append(d); s.mins.append(float(np.percentile([speaker(x) @ s.centre for x in cut], 10)) - margin)
        if not s.lens: s.lens, s.mins = [0.0], [float(np.percentile(s.real, 10)) - margin]
    def limit(s, x): return float(np.interp(len(x) / SR, s.lens, s.mins))
    def sim(s, x): return float(s.speaker(x) @ s.centre)

def references(clips, voice, folder, n=6, seconds=20.0):
    # n reference files of about 20 s, each from different recordings, starting with the most typical ones
    # (cloning gets closer up to 20-30 s of reference; several references keep the intonation from being one copy)
    order = [clips[i] for i in np.argsort(-voice.real) if len(clips[i][2]) > 2 * SR]
    refs = [[] for _ in range(n)]; dur = [0.0] * n; gap = np.zeros(int(0.3 * SR), np.float32)
    for _, _, x in order:
        k = int(np.argmin(dur))
        if dur[k] >= seconds: break
        refs[k] += [x, gap]; dur[k] += len(x) / SR + 0.3
    paths = []
    for k, r in enumerate(refs):
        if not r: continue
        p = f'{folder}/ref_{k}.wav'; sf.write(p, np.concatenate(r[:-1]), SR); paths.append(p)
    return paths

def natural_references(path, clips, folder, n=3, seconds=20.0, seed=0):
    # references that pause like the speaker: VoxCPM2 copies the pausing of its reference. The tight references above join
    # trimmed clips with 0.3 s of digital silence; these use recordings that pause inside themselves (2-5 pauses, <= 22.5
    # characters/s; more than 5 is a list of digits), most pauses per second first, lightly trimmed so each joint is
    # 0.6-1.0 s of the speaker's own room tone. Needs the raw recordings
    # (--me folder with metadata.jsonl + wav); only ids in `clips` are used, so the validation recordings stay out.
    # Tested on 12 sentences x 12 seeds against the tight ones: see data_lake/pauses/RESULTS.md
    rng, keep, cand = np.random.default_rng(seed), {i for i, _, _ in clips}, []
    for r in (json.loads(l) for l in open(f'{path}/metadata.jsonl', encoding='utf-8')):
        if r['id'] not in keep or not os.path.exists(f"{path}/{r['id']}.wav"): continue
        raw = load_audio(f"{path}/{r['id']}.wav")[int(0.15 * SR):]       # the first 0.15 s holds the key click
        x = trim(raw)
        if x is None: continue
        k, span = pauses(x)
        if 2 <= k <= 5 and len(norm_text(r['text'])) / span <= 22.5: cand.append((-k / span, r['id'], raw))
    refs = [[] for _ in range(n)]; dur = [0.0] * n
    for _, i, raw in sorted(cand, key=lambda c: c[:2]):
        k = int(np.argmin(dur))
        if dur[k] >= seconds: break
        x = level(trim(raw, pad=float(rng.uniform(0.3, 0.5)))); refs[k].append(x); dur[k] += len(x) / SR
    paths = []
    for k, r in enumerate(refs):
        if not r: continue
        p = f'{folder}/ref_{k}.wav'; sf.write(p, np.concatenate(r), SR); paths.append(p)
    return paths

# ---------------------------------------------------------------- teachers: speak(text, reference file, seed) -> (audio, rate)
def seed_all(n):
    import torch
    torch.manual_seed(n); np.random.seed(n)
class VoxCPM2:
    # style: "(...)" put in front of every text, VoxCPM2's controllable cloning; prompt: (wav, transcript) for continuation
    # mode on top of the reference. Both off by default
    def __init__(s, lora=None, cfg=2.0, steps=10, style='', prompt=None):
        import torch
        if not hasattr(torch.jit, 'script'): torch.jit.script = lambda f: f     # removed in new torch versions, voxcpm 2.0.3 still uses it
        from voxcpm import VoxCPM
        can_compile = device() == 'cuda' and torch.cuda.get_device_capability()[0] >= 8
        kw = dict(optimize=can_compile)
        if lora:
            from voxcpm.model.voxcpm2 import LoRAConfig
            kw.update(lora_weights_path=lora, lora_config=LoRAConfig(**json.load(open(f'{lora}/lora_config.json'))['lora_config']))
        s.m = VoxCPM.from_pretrained('openbmb/VoxCPM2', load_denoiser=False, **kw); s.cfg, s.steps = cfg, steps
        s.style, s.prompt = style, prompt
    def speak(s, text, ref, seed):
        # reference only, no transcript: the continuation mode skips words far more often (Alania-2 report: 21.9% against 1.7%)
        seed_all(seed)
        kw = dict(prompt_wav_path=s.prompt[0], prompt_text=s.prompt[1]) if s.prompt else {}
        return s.m.generate(text=s.style + text, reference_wav_path=ref, cfg_value=s.cfg, inference_timesteps=s.steps, **kw), s.m.tts_model.sample_rate
class XTTS:
    # needs `pip install coqui-tts` and COQUI_TOS_AGREED=1 (you accept the non-commercial Coqui licence)
    def __init__(s):
        from TTS.api import TTS
        s.m = TTS('tts_models/multilingual/multi-dataset/xtts_v2').to(device())
    def speak(s, text, ref, seed):
        seed_all(seed)
        return np.asarray(s.m.tts(text=text, speaker_wav=ref, language='tr'), np.float32), 24000

# ---------------------------------------------------------------- sentences
def alania_texts(shards):
    # only the text columns of the parquet files are downloaded, not the audio
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    for i in shards:
        with fs.open(f'datasets/cloud0day3/alania-synthetic-speech-tr/data/cc-by/train-{i:05d}.parquet') as f:
            for r in pq.read_table(f, columns=['id', 'text_spoken', 'text_category']).to_pylist():
                yield dict(id=r['id'], text=r['text_spoken'], cat=r['text_category'])

def pick_sentences(rows, n, leak, min_chars=15, max_chars=180, seed=0):
    # n sentences: every category gets a fair share, and inside a category the ones with rarer letter triples come first,
    # so a small set still covers the sounds of Turkish. The rarest 20% are skipped: mostly foreign names and typos
    seen, good = set(), []
    for r in rows:
        t, why = spoken_text(re.sub(r'^[\s\-–—•]+', '', r['text'] or ''))
        if why: continue
        k = plain(t)
        if not min_chars <= len(k) <= max_chars or k in seen or leak.hit(t): continue
        seen.add(k); good.append(dict(id=r['id'], text=t[0].upper().replace('I', 'İ') + t[1:] if t[0] == 'i' else t[0].upper() + t[1:],
                                      cat=r.get('cat') or 'other', k=f' {k} '))
    np.random.default_rng(seed).shuffle(good)
    count = collections.Counter(r['k'][i:i + 3] for r in good for i in range(len(r['k']) - 2))
    for r in good:
        g = {r['k'][i:i + 3] for i in range(len(r['k']) - 2)}
        r['rare'] = sum(count[x] ** -0.5 for x in g) / len(g)
    cats = collections.defaultdict(list)
    good.sort(key=lambda r: -r['rare'])
    for r in good[len(good) // 5:]: cats[r['cat']].append(r)
    out, queues = [], [iter(v) for _, v in sorted(cats.items())]
    while queues and len(out) < n:
        for q in list(queues):
            r = next(q, None)
            if r is None: queues.remove(q); continue
            out.append(dict(id=r['id'], text=r['text'], cat=r['cat']))
            if len(out) == n: break
    return out

# ---------------------------------------------------------------- the loop
def slow_down(x, speed):
    # same pitch and voice, slower pace (WSOLA). speed 0.87: 13% longer
    from audiotsm import wsola
    from audiotsm.io.array import ArrayReader, ArrayWriter
    w = ArrayWriter(1); wsola(1, speed=speed).run(ArrayReader(np.asarray(x, np.float32)[None]), w)
    return w.data[0].astype(np.float32)

def untried(items, folder):
    # the items an earlier run in `folder` neither kept nor rejected
    keys = {m['key'] for p in glob.glob(f'{folder}/train_*.jsonl') + [f'{folder}/rejected.jsonl'] for m in Writer._lines(p)}
    return [it for it in items if str(it['id']) not in keys]

def distill(items, teacher, refs, voice, asr, writer, max_cer=0.05, tries=3, listen=20, log=print, speed=1.0):
    t0, made = time.time(), 0.0
    os.makedirs(f'{writer.out}/listen', exist_ok=True)
    stats = collections.defaultdict(list)
    for n, it in enumerate(items):
        key = str(it['id'])
        if key in writer.done: continue
        fails = []
        for k in range(tries):
            seed = zlib.crc32(f'{key}|{k}'.encode())
            ref = refs[seed % len(refs)]
            y, sr = teacher.speak(it['text'], ref, seed)
            made += len(y) / sr
            x = trim(resample(y, sr)); why, sim, c = 'silence', None, None
            if x is not None and speed != 1: x = slow_down(x, speed)       # before the checks, so they judge what is kept
            if x is not None:
                x = level(x); why = clip_problem(x, it['text'])
            if why is None:
                c = cer(it['text'], asr(x)['text']); why = 'words' if c > max_cer else None
            if why is None:
                sim = voice.sim(x); why = 'voice' if sim < voice.limit(x) else None
            if c is not None: stats['cer'].append(c)
            if sim is not None: stats['sim'].append(sim)
            if why is None: break
            fails.append(why)
        if why is None:
            writer.add(key, x, it['text'], ME, cat=it['cat'], cer=round(c, 4), sim=round(sim, 4), ref=os.path.basename(ref), tries=k + 1, **({'speed': speed} if speed != 1 else {}))
            if len(glob.glob(f'{writer.out}/listen/*.wav')) < listen: sf.write(f"{writer.out}/listen/{len(glob.glob(f'{writer.out}/listen/*.wav')):02d}.wav", x, SR)
        else: writer.reject(key, why, text=it['text'], fails=fails)
        if (n + 1) % 50 == 0:
            el = time.time() - t0
            log(f'{n + 1}/{len(items)} | {writer.summary()} | {el / 60:.1f} min, {el / max(made, 1e-6):.2f} s of compute per s of audio')
    writer.flush()
    r = dict(kept=writer.clips, hours=writer.seconds / 3600, rejected=dict(writer.reasons), real_sim_median=float(np.median(voice.real)), sim_limits=dict(zip(voice.lens, voice.mins)),
             first_pass_cer=float(np.mean(stats['cer'])) if stats['cer'] else None, sim_median=float(np.median(stats['sim'])) if stats['sim'] else None,
             minutes=(time.time() - t0) / 60)
    json.dump(r, open(f'{writer.out}/report.json', 'w'), indent=1); log(json.dumps(r))
    return r

def prep_lora(clips, folder, base):
    # files for VoxCPM's own trainer: python scripts/train_voxcpm_finetune.py --config_path <folder>/lora.yaml
    os.makedirs(f'{folder}/wav', exist_ok=True)
    with open(f'{folder}/train.jsonl', 'w', encoding='utf-8') as f:
        for i, t, x in clips:
            sf.write(f'{folder}/wav/{i}.wav', x, SR)
            f.write(json.dumps(dict(audio=os.path.abspath(f'{folder}/wav/{i}.wav'), text=t), ensure_ascii=False) + '\n')
    a = os.path.abspath(folder)
    open(f'{folder}/lora.yaml', 'w').write(f'''pretrained_path: {base}
train_manifest: {a}/train.jsonl
val_manifest: null
sample_rate: 16000
out_sample_rate: 48000
batch_size: 2
grad_accum_steps: 8
num_workers: 2
preprocessing_num_workers: 2
num_iters: 400
max_steps: 400
log_interval: 10
valid_interval: 400
save_interval: 200
learning_rate: 0.0001
weight_decay: 0.01
warmup_steps: 40
max_batch_tokens: 8192
max_grad_norm: 1.0
save_path: {a}/ckpt
tensorboard: {a}/logs
lambdas: {{loss/diff: 1.0, loss/stop: 1.0}}
lora: {{enable_lm: true, enable_dit: true, enable_proj: false, r: 32, alpha: 32, dropout: 0.0}}
''')
    print(f'{len(clips)} clips, {sum(len(x) for _, _, x in clips) / SR / 60:.1f} min -> {folder}/lora.yaml')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--me', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=100, help='sentences to try; 8000 gives about 8 hours')
    ap.add_argument('--teacher', choices=['voxcpm2', 'xtts'], default='voxcpm2'); ap.add_argument('--lora')
    ap.add_argument('--texts', help='jsonl or json list with id, text, cat; default: Alania shards that pretraining did not use')
    ap.add_argument('--text_shards', type=int, nargs=2, default=[101, 105]); ap.add_argument('--max_cer', type=float, default=0.05)
    ap.add_argument('--whisper', default='large-v3-turbo')
    ap.add_argument('--speed', type=float, default=1.0, help='0.87 slows VoxCPM2 to Alperen\'s pace (20.5 against 17.7 characters/s); needs pip install audiotsm')
    ap.add_argument('--after', metavar='DIR', help='skip the sentences an earlier run in DIR already tried, so a new --out holds only new ones')
    ap.add_argument('--prep_lora', metavar='VOXCPM2_FOLDER', help='only write the LoRA training files to --out and stop')
    ap.add_argument('--refs', choices=['tight', 'natural'], default='tight',
                    help='natural: references from recordings that pause, joined with real room tone (more pauses, see data_lake/pauses)')
    ap.add_argument('--style', default='', help='VoxCPM2 instruction in front of every text, e.g. "(calm, natural pace with short pauses between phrases)"')
    ap.add_argument('--cfg', type=float, default=2.0, help='VoxCPM2 guidance')
    a = ap.parse_args()
    mimi = Mimi()
    clips, val = load_me(a.me, mimi)
    print(f'{len(clips)} real clips, {sum(len(x) for _, _, x in clips) / SR / 60:.1f} min; {len(val)} validation sentences kept out')
    if a.prep_lora: prep_lora(clips, a.out, a.prep_lora); raise SystemExit
    leak = LeakCheck(freya_sentences() + val)
    if a.texts:
        s = open(a.texts, encoding='utf-8').read()
        rows = json.loads(s) if s.lstrip().startswith('[') else [json.loads(l) for l in s.splitlines() if l.strip()]
    else: rows = alania_texts(range(*a.text_shards))
    items = pick_sentences(rows, a.n, leak)
    print(f'{len(items)} sentences, for example: {[i["text"] for i in items[:3]]}')
    voice = Voice(clips, Speaker())
    print(f'real recordings: similarity median {np.median(voice.real):.3f}, a clip needs {dict(zip(voice.lens, np.round(voice.mins, 3)))} by seconds')
    writer = Writer(a.out, mimi, per_shard=100)                  # small files: a stopped Colab loses little
    if a.after: items = untried(items, a.after); print(f'{len(items)} sentences not tried in {a.after}')
    with tempfile.TemporaryDirectory() as tmp:
        refs = natural_references(a.me, clips, tmp) if a.refs == 'natural' else references(clips, voice, tmp)
        teacher = VoxCPM2(a.lora, cfg=a.cfg, style=a.style) if a.teacher == 'voxcpm2' else XTTS()
        distill(items, teacher, refs, voice, Whisper(a.whisper), writer, a.max_cer, speed=a.speed)
