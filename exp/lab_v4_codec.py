"""v4 bake-off: train and score the models of exp/v4_models.py under one budget.

  # Colab A100, 15-minute small-preset ablation on 20 Alania shards (~71 h), results to Drive when it is mounted:
  # (exp/run_v4_bakeoff.sh runs the whole bake-off, exp/run_v4_stage1.sh the 2-epoch screening of more variants)
  python exp/lab_v4_codec.py --model ar_flow --preset small --alania 1 21 --steps 6000 --opt normuon --score 99
  # CPU smoke run on a few local recordings:
  python exp/lab_v4_codec.py --model mmdit_flow --preset tiny --wavdir ~/yz50-tts-runs/nat/me_raw --limit 48 \
      --steps 20 --device cpu --out /tmp/v4_smoke

Data. Sources are read once and cached as feature shards in --cache (resumable; a rerun skips finished shards):
  --alania A B   Alania parquet shards A..B-1 from the Hub (same source and filters as exp/prep_alania.py)
  --wavdir DIR   DIR/metadata.jsonl lines {"id", "text"[, "speaker"]} + DIR/<id>.wav
  --manifest F   jsonl lines {"audio": path, "text": ...[, "speaker": id]}
Real speech, mixed into every epoch so that --real_frac of the audio is real (default 0.2 when one of these is given):
  --issai N      N hours of the ISSAI Turkish Speech Corpus, streamed through the source and gates of pipeline/scrape.py
  --issai_dir D  real speech filtered earlier: a --wavdir folder, or feature shards (*.npz) written by this script
  --extra_wavdir D  one more folder of real recordings, same layout as --wavdir
Mel statistics and the val_* losses come from the main sources only, so runs with and without real speech stay comparable;
real speech has its own held-out clips (val_real_*).
Features: mel models get 24 kHz 100-bin log-Mel (n_fft 1024, hop 256 -> 93.75 Hz; exactly the input of
charactr/vocos-mel-24khz, so `pip install vocos` voices it directly), normalised per bin with stats from the training
cache; dual_ar_mimi16 gets 16 Mimi codebooks at 12.5 Hz. Every clip whose text matches a Freya-TR-Eval sentence or one
of the held-out readings (same sentence or a shared 5-word run) is dropped at extraction (pipeline.core.LeakCheck).

Training: Muon or NorMuon (--opt) on hidden matrices + AdamW on the rest (v4_models.build_optimizers), WSD learning rate
(linear warmup, flat, 1-sqrt cooldown over the last --decay_frac), weight EMA used for every eval, sample and the final
checkpoint, bf16 autocast on GPU, length-bucketed batches capped by --batch_seconds of audio. Checkpoints are atomic and
the run resumes from <out>/<run>_resume.pt after a lost session, if the model and optimiser settings are still the same.

Telemetry: every --eval_every steps the validation losses of the EMA weights, gap_flow (validation - training flow loss of
the last 50 steps; gap_loss for dual_ar_mimi16) and delta_val (change of val_loss since the last eval). Every
--eval_wer_every steps the 25 pick25 sentences are spoken and judged (pick25_wer, _cer, _utmos, _pauses, _cps). The judges
are loaded once, before training; Whisper leaves the GPU between uses. The snapshot changes nothing about the training: its
random numbers are its own and its time is not counted in `minutes`.

Scoring: --score N sentences of --split, with the splits of exp/bench.py. pick (every 5th sentence, 99) and pick25 are for
comparing models; held and full contain the 396 held-out sentences, are for final numbers only and need --allow_held.
"""
import gc
import os
import sys
import glob
import json
import math
import time
import zlib
import argparse
import contextlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import bench                                                  # noqa: E402  Freya-TR-Eval splits and the held-out guard
import lab                                                    # noqa: E402  text normalisation + ids, Freya protocol
import v4_models as V                                         # noqa: E402
from mel_vocoder import MelSpec, Vocoder, SR, MEL_FPS         # noqa: E402

MIMI_FPS, MIMI_SPF = 12.5, 1920
SHARD_CLIPS = 2000
DEMO = ['Merhaba, bu ses sıfırdan eğitilmiş küçük bir modelden geliyor.', 'Yarın sabah saat dokuzda toplantımız var, unutma.']


def is_mel(kind):
    return kind in ('ar_flow', 'mmdit_flow', 'f5_flow')


def default_out():
    on_colab = 'google.colab' in sys.modules or os.path.exists('/content')
    drive = '/content/drive/MyDrive/yz50-demo-day/experiments/v4'
    if on_colab and os.path.isdir('/content/drive/MyDrive'):
        return drive
    return os.path.join(os.path.dirname(HERE), 'runs', 'v4')


# ==================================================================== leak guard
def leak_checker(enabled=True):
    """pipeline.core.LeakCheck over Freya-TR-Eval + the held-out readings. Fails loudly if Freya can't be fetched."""
    from pipeline.core import LeakCheck, freya_sentences
    from codec_vs_mel_ceiling import HELD_OUT
    if not enabled:
        return LeakCheck([])
    return LeakCheck(freya_sentences() + HELD_OUT)


# ==================================================================== sources -> (audio float32 @ 24 kHz, text, speaker)
def read_audio(path_or_bytes):
    import io
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes,
                    dtype='float32', always_2d=True)
    x = x.mean(1)
    if sr != SR:
        g = math.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return np.clip(x, -1, 1)


def iter_wavdir(d, speaker):
    for line in open(os.path.join(d, 'metadata.jsonl'), encoding='utf-8'):
        m = json.loads(line)
        yield lambda m=m: read_audio(os.path.join(d, m['id'] + '.wav')), m['text'], int(m.get('speaker', speaker))


def iter_manifest(path, speaker):
    for line in open(path, encoding='utf-8'):
        m = json.loads(line)
        yield lambda m=m: read_audio(m['audio']), m['text'], int(m.get('speaker', speaker))


def iter_alania(a, b, tmp):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    for idx in range(a, b):
        f = hf_hub_download('cloud0day3/alania-synthetic-speech-tr', f'data/cc-by/train-{idx:05d}.parquet',
                            repo_type='dataset', local_dir=tmp)
        rows = pq.read_table(f, columns=['audio', 'text_spoken', 'duration', 'gender']).to_pylist()
        for r in rows:
            if r['duration'] <= 16.0 and r['text_spoken']:
                yield (lambda r=r: read_audio(r['audio']['bytes'])), r['text_spoken'], \
                    (lab.MALE if r['gender'] == 'male' else lab.FEMALE)
        os.remove(f)


def iter_issai(hours, log, pairs=None):
    """`hours` of ISSAI speech that passes the gates of pipeline/scrape.py: text that can be read aloud, 1-16 s, speaking
    rate, clipping, SNR >= 20 dB, clear pitch (which also gives the MALE / FEMALE tag). Same source, gates and level as the
    best_mix run in RESULTS.md. The archive is streamed, never stored; it is in a fixed order, so an interrupted cache
    can go on where it stopped. The corpus is 16 kHz audio: its Mel is almost empty above 8 kHz (the top 13 bins)."""
    import collections
    from pipeline import scrape
    gates = dict(snr=20.0, speaker=None, mos=None, min_mos=0)
    kept, reasons = 0.0, collections.Counter()
    for p in (scrape.issai_pairs() if pairs is None else pairs):
        if kept >= hours * 3600:
            break
        _, x, text, tag, _, why = scrape.prep((*p, gates))
        if why:
            reasons[why] += 1; continue
        kept += len(x) / SR
        yield (lambda x=x: x), text, tag
    log(f'issai: {kept / 3600:.2f} h kept, rejected {dict(reasons.most_common())}')


def real_sources(a, log):
    """[(name, iterator)] for build_cache and [finished feature shards] of the real-speech flags."""
    sources, shards = [], []
    if a.issai:
        sources.append((f'issai_{a.issai:g}h', iter_issai(a.issai, log)))
    for d in (a.issai_dir, a.extra_wavdir):
        if d and os.path.exists(os.path.join(d, 'metadata.jsonl')):
            sources.append((f'real_{os.path.basename(os.path.normpath(d))}', iter_wavdir(d, a.speaker)))
        elif d:
            found = sorted(p for p in glob.glob(f'{d}/*.npz') if not p.endswith('.part.npz'))
            if not found:
                raise SystemExit(f'{d}: neither metadata.jsonl with wavs nor feature shards (*.npz)')
            for p in found:
                with np.load(p) as z:
                    if not {'feat', 'lens', 'text', 'text_lens', 'speaker'} <= set(z.files):
                        raise SystemExit(f'{p} is not a feature shard of this script (it has {z.files})')
            shards += found
    return sources, shards


# ==================================================================== feature cache
class Featurizer:
    def __init__(self, kind, dev):
        self.kind, self.dev = kind, dev
        if is_mel(kind):
            self.mel = MelSpec().to(dev)
        else:
            from transformers import MimiModel
            self.mimi = MimiModel.from_pretrained('kyutai/mimi').to(dev).eval()

    @torch.no_grad()
    def __call__(self, wav):
        x = torch.from_numpy(wav).to(self.dev)
        if is_mel(self.kind):
            return self.mel(x).cpu().numpy().astype(np.float16)                       # (T, 100)
        c = self.mimi.encode(x[None, None], num_quantizers=V.MIMI_CB).audio_codes[0]  # (16, T)
        return c[:, :math.ceil(len(wav) / MIMI_SPF)].T.cpu().numpy().astype(np.int16)


def build_cache(sources, cache, kind, dev, leak, max_seconds, limit, log):
    """Stream every source through the featuriser into cache/<name>_<i>.npz shards. Returns the shard paths."""
    os.makedirs(cache, exist_ok=True)
    feat = None
    paths = []
    for name, it in sources:
        done = sorted(glob.glob(f'{cache}/{name}_*.npz'))
        if done and os.path.exists(f'{cache}/{name}.complete'):
            paths += done; continue
        feat = feat or Featurizer(kind, dev)
        buf, shard, n_seen, n_leak, t0 = [], 0, 0, 0, time.time()

        def flush():
            nonlocal buf, shard
            if not buf:
                return
            p = f'{cache}/{name}_{shard:04d}.npz'
            if not os.path.exists(p):
                np.savez(p[:-4] + '.part.npz', feat=np.concatenate([b[0] for b in buf]),
                         lens=np.array([len(b[0]) for b in buf], np.int32),
                         text=np.concatenate([b[1] for b in buf]).astype(np.int16),
                         text_lens=np.array([len(b[1]) for b in buf], np.int32),
                         speaker=np.array([b[2] for b in buf], np.int8))
                os.replace(p[:-4] + '.part.npz', p)
            paths.append(p); shard += 1; buf = []

        for load, text, spk in it:
            if limit and n_seen >= limit:
                break
            ids = lab.encode_text(text)
            if not ids:
                continue
            if leak.hit(text):
                n_leak += 1; continue
            n_seen += 1
            if os.path.exists(f'{cache}/{name}_{shard:04d}.npz'):    # resumed: this shard is already on disk
                if n_seen % SHARD_CLIPS == 0:
                    paths.append(f'{cache}/{name}_{shard:04d}.npz'); shard += 1
                continue
            wav = load()
            if len(wav) > max_seconds * SR or len(wav) < SR // 4:
                continue
            buf.append((feat(wav), np.array(ids, np.int16), spk))
            if n_seen % SHARD_CLIPS == 0:
                flush()
                log(f'cache {name}: {n_seen} clips, {n_leak} leak-dropped | {(time.time() - t0) / 60:.1f} min')
        flush()
        open(f'{cache}/{name}.complete', 'w').write(json.dumps(dict(clips=n_seen, leak_dropped=n_leak)))
        log(f'cache {name}: done, {n_seen} clips, {n_leak} dropped by LeakCheck')
    return sorted(set(paths))


class Clips:
    """All cached clips indexed cleanly with disk-backed memmap (so 71h-2000h of Mel fits in <300 MB RAM).

    real_paths: shards of real speech. They get their own real_train_ids / real_val_ids, and train_ids / val_ids are the
    same as without them."""

    def __init__(self, paths, val_mod=100, max_val=300, real_paths=()):
        n_main = len(paths)
        paths = list(paths) + list(real_paths)
        lens, texts, spk = [], [], []
        feat_dim, feat_dtype = None, None
        for p in paths:
            with np.load(p) as d:
                lens.append(d['lens']); spk.append(d['speaker'])
                to = np.concatenate([[0], np.cumsum(d['text_lens'])])
                t = d['text']
                texts += [t[to[i]:to[i + 1]] for i in range(len(d['text_lens']))]
                if feat_dim is None:
                    f0 = d['feat']
                    feat_dim, feat_dtype = f0.shape[1:], f0.dtype
        self.lens = np.concatenate(lens).astype(np.int64)
        self.offs = np.concatenate([[0], np.cumsum(self.lens)[:-1]])
        self.text, self.speaker = texts, np.concatenate(spk).astype(np.int64)
        total = int(self.lens.sum())
        key = zlib.crc32('|'.join(f'{os.path.abspath(p)}:{os.path.getsize(p)}' for p in paths).encode()) & 0xffffffff
        mmap_path = os.path.join(os.path.dirname(os.path.abspath(paths[0])), f'.feat_{key:08x}.mmap')
        shape = (total,) + tuple(feat_dim)
        need_bytes = total * int(np.prod(feat_dim)) * np.dtype(feat_dtype).itemsize
        if not (os.path.exists(mmap_path) and os.path.getsize(mmap_path) == need_bytes):
            part = mmap_path + '.part'
            mm = np.memmap(part, dtype=feat_dtype, mode='w+', shape=shape)
            pos = 0
            for p in paths:
                with np.load(p) as d:
                    f = d['feat']
                    mm[pos:pos + len(f)] = f
                    pos += len(f)
            mm.flush()
            del mm
            os.replace(part, mmap_path)
        self.feat = np.memmap(mmap_path, dtype=feat_dtype, mode='r', shape=shape)
        h = np.array([zlib.crc32(t.tobytes()) % val_mod for t in texts])
        first_real = sum(len(x) for x in lens[:n_main])

        def split(lo, hi):
            ids = np.arange(lo, hi)
            val = ids[h[lo:hi] == 0][:max_val]
            if len(val) == 0:                                  # tiny caches: still hold something out
                val = ids[-max(1, len(ids) // 10):]
            return np.setdiff1d(ids, val), val
        self.train_ids, self.val_ids = split(0, first_real)
        self.real_train_ids, self.real_val_ids = split(first_real, len(texts))

    def feature(self, i):
        return np.array(self.feat[self.offs[i]:self.offs[i] + self.lens[i]], copy=True)


def mel_stats(clips, n=2000):
    ids = clips.train_ids[:n]
    x = np.concatenate([clips.feature(i).astype(np.float32) for i in ids])
    return dict(mean=x.mean(0).tolist(), std=np.maximum(x.std(0), 1e-3).tolist())


class Batches:
    """Length-bucketed batches with at most `frames` feature frames each (pad included).

    An epoch is every clip of `ids` once, plus random clips of `real_ids` until they are `real_frac` of its audio. They
    are shuffled together before the bucketing, so nearly every batch holds both. A real pool larger than its share is
    sampled anew each epoch. A smaller one is repeated, and copies of a clip (same length) then often share a batch."""

    def __init__(self, clips, ids, frames, seed, max_batch=128, real_ids=(), real_frac=0.0):
        self.clips, self.ids, self.frames, self.max_batch = clips, np.asarray(ids), frames, max_batch
        self.real_ids, self.real_frac = np.asarray(real_ids, np.int64), real_frac
        assert not real_frac or len(self.real_ids), 'real_frac needs real clips'
        self.epoch, self.ptr = 0, 0
        self.rng = np.random.default_rng(seed)
        self.plan()

    def draw_real(self):
        want = self.clips.lens[self.ids].sum() * self.real_frac / (1 - self.real_frac)
        rounds = math.ceil(want / self.clips.lens[self.real_ids].sum())
        ids = np.concatenate([self.rng.permutation(self.real_ids) for _ in range(rounds)])
        return ids[:np.searchsorted(np.cumsum(self.clips.lens[ids]), want) + 1]

    def plan(self):
        ids = np.concatenate([self.ids, self.draw_real()]) if self.real_frac else self.ids
        ids = self.rng.permutation(ids)
        out = []
        for g in range(0, len(ids), 50 * self.max_batch):          # sort inside large random groups
            grp = sorted(ids[g:g + 50 * self.max_batch], key=lambda i: self.clips.lens[i])
            cur = []
            for i in grp:
                if cur and (max(self.clips.lens[j] for j in cur + [i]) * (len(cur) + 1) > self.frames
                            or len(cur) >= self.max_batch):
                    out.append(cur); cur = []
                cur.append(i)
            if cur:
                out.append(cur)
        self.batches = [out[k] for k in self.rng.permutation(len(out))]
        self.ptr = 0

    def next(self):
        if self.ptr >= len(self.batches):
            self.epoch += 1; self.plan()
        b = self.batches[self.ptr]; self.ptr += 1
        return b


def collate(clips, ids, kind, norm, dev):
    B = len(ids)
    L = max(len(clips.text[i]) for i in ids)
    T = max(int(clips.lens[i]) for i in ids)
    text = torch.zeros(B, L, dtype=torch.long)
    tlen = torch.tensor([len(clips.text[i]) for i in ids])
    flen = torch.tensor([int(clips.lens[i]) for i in ids])
    if is_mel(kind):
        feat = torch.zeros(B, T, V.N_MELS)
    else:
        feat = torch.zeros(B, T, V.MIMI_CB, dtype=torch.long)
    for b, i in enumerate(ids):
        text[b, :tlen[b]] = torch.from_numpy(clips.text[i].astype(np.int64))
        f = torch.from_numpy(clips.feature(i).astype(np.float32 if is_mel(kind) else np.int64))
        feat[b, :flen[b]] = (f - norm[0]) / norm[1] if is_mel(kind) else f
    batch = dict(text=text.to(dev), text_mask=V.lengths_to_mask(tlen, L).to(dev),
                 speaker=torch.from_numpy(clips.speaker[ids]).to(dev))
    fmask = V.lengths_to_mask(flen, T).to(dev)
    feat = feat.to(dev) * (fmask[..., None] if is_mel(kind) else fmask[..., None].long())
    return batch, feat, fmask


def run_model(model, kind, batch, feat, fmask, generator=None):
    return model(batch['text'], batch['text_mask'], feat, fmask, batch['speaker'], generator=generator)


# ==================================================================== schedule + EMA
def wsd_factor(step, total, warmup, decay_frac, min_frac=0.0):
    """Warmup-Stable-Decay: linear warmup, flat, then a 1-sqrt cooldown to min_frac over the last decay_frac."""
    if step < warmup:
        return (step + 1) / warmup
    start = int(total * (1 - decay_frac))
    if step < start:
        return 1.0
    p = min(1.0, (step - start) / max(1, total - start))
    return min_frac + (1 - min_frac) * (1 - math.sqrt(p))


class EMA:
    """fp32 exponential moving average of the weights; decay warms up as min(decay, (1 + n) / (10 + n))."""

    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items() if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].lerp_(v.float(), 1 - d)

    @contextlib.contextmanager
    def applied(self, model):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadow}
        model.load_state_dict({k: v.to(backup[k].dtype) for k, v in self.shadow.items()}, strict=False)
        try:
            yield model
        finally:
            model.load_state_dict(backup, strict=False)


# ==================================================================== synthesis + scoring
def default_temp(kind):
    return 0.7 if is_mel(kind) else 0.8


class Synth:
    """Text -> audio with a trained model; mel models via Vocos (or its fallbacks), dual_ar_mimi16 via Mimi."""

    def __init__(self, kind, norm, dev, vocoder='auto'):
        self.kind = kind
        self.norm = None if norm is None else (norm[0].to(dev), norm[1].to(dev))
        self.dev = dev
        if is_mel(kind):
            self.voc = Vocoder(vocoder, dev)
        else:
            from transformers import MimiModel
            self.mimi = MimiModel.from_pretrained('kyutai/mimi').to(dev).eval()

    @torch.no_grad()
    def __call__(self, model, texts, speaker, cfg_scale=2.0, n_steps=16, seed=0, temp=None):
        """temp: scale of the flow models' starting noise / softmax temperature of dual_ar_mimi16; None = default_temp."""
        ids = [lab.encode_text(t) for t in texts]
        L = max(len(x) for x in ids)
        text = torch.zeros(len(ids), L, dtype=torch.long, device=self.dev)
        for b, x in enumerate(ids):
            text[b, :len(x)] = torch.tensor(x)
        tmask = text > 0
        spk = torch.full((len(ids),), speaker, dtype=torch.long, device=self.dev)
        g = torch.Generator(device=self.dev).manual_seed(seed)
        kw = dict(cfg_scale=cfg_scale, generator=g, temperature=default_temp(self.kind) if temp is None else temp)
        if self.kind == 'ar_flow':
            kw.update(max_patches=int(3 * L + 20), n_steps=n_steps)
        elif is_mel(self.kind):
            kw.update(n_steps=n_steps)
        else:
            kw.update(max_frames=int(1.5 * L + 20))
        model.eval()
        outs = model.generate(text, tmask, spk, **kw)
        wavs = []
        for o in outs:
            if len(o) < 2:
                wavs.append(np.zeros(SR // 10, np.float32)); continue
            if is_mel(self.kind):
                wavs.append(self.voc(o.float() * self.norm[1] + self.norm[0]))
            else:
                wavs.append(self.mimi.decode(o.T[None].long()).audio_values[0, 0].float().cpu().numpy())
        model.train()
        return wavs


def score_items(items, split='pick', n_sent=99, allow_held=False):
    """[(index in the file, item)] of a bench.py split; fewer than the split holds = evenly spread inside that split.
    held and full raise PermissionError without allow_held."""
    sel = bench.select(items, split, allow_held)
    return sel if n_sent >= len(sel) else [sel[i * len(sel) // n_sent] for i in range(n_sent)]


def free_cuda(dev):
    """Whisper (CTranslate2) allocates outside torch: give it the blocks torch only keeps for later."""
    gc.collect()
    if dev == 'cuda':
        torch.cuda.empty_cache()


class Judge:
    """Whisper + UTMOS, loaded once per process. Whisper is on the GPU only inside `with judge.awake():`."""

    def __init__(self, dev, whisper, log):
        self.dev = dev
        lab.preload_cuda_libs()
        free_cuda(dev)
        from faster_whisper import WhisperModel
        self.asr = WhisperModel(whisper, device=dev, compute_type='float16' if dev == 'cuda' else 'int8')
        try:
            self.utmos = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True).to(dev).eval()
        except Exception as e:
            log(f'UTMOS unavailable: {e!r}'[:200]); self.utmos = None
        self.park()

    def park(self):
        if self.dev == 'cuda':
            self.asr.model.unload_model(to_cpu=True)

    @contextlib.contextmanager
    def awake(self):
        free_cuda(self.dev)
        if self.dev == 'cuda':
            self.asr.model.load_model()
        try:
            yield self
        finally:
            self.park()
            free_cuda(self.dev)

    def hear(self, w):
        from scipy.signal import resample_poly
        a16 = resample_poly(resample_poly(w, 1, 3), 2, 1).astype(np.float32)                      # 24k -> 8k -> 16k
        return ' '.join(s.text for s in self.asr.transcribe(a16, language='tr', beam_size=5)[0])

    @torch.no_grad()
    def mos(self, w):
        from scipy.signal import resample_poly
        if self.utmos is None:
            return float('nan')
        return float(self.utmos(torch.tensor(resample_poly(w, 2, 3).astype(np.float32), device=self.dev)[None], 16000))


def score(model, synth, judge, dev, n_sent, speaker, cfg_scale, out_dir, run, split='pick', allow_held=False, temp=None):
    """Sentences of a Freya-TR-Eval split, faster-whisper after the 8 kHz round trip, UTMOS, pauses and characters per
    second (the last two as in exp/bench.py: means over the clips; a silent clip has neither)."""
    from jiwer import wer, cer
    from naturalness import pace
    temp = default_temp(synth.kind) if temp is None else temp
    sel = score_items(bench.load_items(), split, n_sent, allow_held)
    items = [it for _, it in sel]
    t0 = time.time()
    order = sorted(range(len(items)), key=lambda i: len(items[i]['text']))
    res = [None] * len(items)
    for j in range(0, len(order), 16):
        ids = order[j:j + 16]
        for i, w in zip(ids, synth(model, [items[i]['text'] for i in ids], speaker, cfg_scale, temp=temp)):
            res[i] = w
    gen_s, audio_s = time.time() - t0, sum(len(w) for w in res) / SR
    refs = [lab.normalize_tr(it['text']) for it in items]
    with judge.awake():
        hyps = [lab.normalize_tr(judge.hear(w)) or '-' for w in res]
        mos = [judge.mos(w) for w in res]
    paces = [pace(w, len(lab.norm_text(it['text']))) for it, w in zip(items, res)]
    mean = lambda k: float(np.mean([p[k] for p in paces if p])) if any(paces) else float('nan')
    os.makedirs(f'{out_dir}/wav', exist_ok=True)
    for i in range(min(3, len(res))):
        lab.save_wav(f'{out_dir}/wav/{run}_score_{i}.wav', res[i])
    return dict(wer=wer(refs, hyps), cer=cer(refs, hyps), utmos=float(np.mean(mos)),
                pauses=mean('pauses'), cps=mean('chars_per_s'),
                split=split, n=len(items), idx=[i for i, _ in sel], cfg_scale=cfg_scale, temp=temp,
                gen_rtf=gen_s / max(audio_s, 1e-6), mean_len_s=audio_s / len(items),
                examples=[dict(ref=r, hyp=h) for r, h in list(zip(refs, hyps))[:5]])


def results_table(res):
    """results_v4.json -> Markdown, best WER first. val_flow and gap_flow are from the last eval."""
    cols = ['run', 'params', 'WER', 'CER', 'UTMOS', 'pauses', 'cps', 'val_flow', 'gap_flow', 'RTF', 'train min']
    num = lambda v, f: '-' if v is None else format(v, f)
    rows = []
    for name, r in res.items():
        s = r.get('score') or {}
        last = next((h for h in reversed(r['hist']) if 'val_loss' in h), {})
        rows.append((s.get('wer', math.inf), [
            name, f"{r['params'] / 1e6:.1f}M", num(s.get('wer'), '.1%'), num(s.get('cer'), '.1%'), num(s.get('utmos'), '.2f'),
            num(s.get('pauses'), '.2f'), num(s.get('cps'), '.1f'), num(last.get('val_flow'), '.4f'), num(last.get('gap_flow'), '+.4f'),
            num(s.get('gen_rtf'), '.3f'), f"{r['minutes']:.0f}"]))
    lines = [cols, ['---'] * len(cols)] + [r for _, r in sorted(rows, key=lambda x: x[0])]
    return '\n'.join('| ' + ' | '.join(x) + ' |' for x in lines)


def load_run(path, dev='cpu'):
    """A finished run (<out>/<run>.pt, EMA weights) -> (model in eval mode, mel normalisation (mean, std) or None)."""
    ck = torch.load(path, map_location=dev, weights_only=False)
    model = V.MODELS[ck['kind']](V.config_from_dict(ck['cfg'])).to(dev)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck['model'].items()})
    norm = ck['mel_norm'] and (torch.tensor(ck['mel_norm']['mean']), torch.tensor(ck['mel_norm']['std']))
    return model.eval(), norm


# ==================================================================== training
def train(a, log):
    dev, kind = a.device, a.model
    run = a.run or f'{kind}_{a.preset}'
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    fps = MEL_FPS if is_mel(kind) else MIMI_FPS

    sources = []
    if a.alania:
        sources.append((f'alania{a.alania[0]}-{a.alania[1]}', iter_alania(a.alania[0], a.alania[1], f'{a.cache}/tmp')))
    if a.wavdir:
        sources.append((f'wavdir_{os.path.basename(os.path.normpath(a.wavdir))}', iter_wavdir(a.wavdir, a.speaker)))
    if a.manifest:
        sources.append((f'manifest_{os.path.splitext(os.path.basename(a.manifest))[0]}', iter_manifest(a.manifest, a.speaker)))
    assert sources, 'give at least one of --alania / --wavdir / --manifest'
    real, real_paths = real_sources(a, log)
    feat_kind = 'mel' if is_mel(kind) else 'mimi16'
    cache = os.path.join(a.cache, feat_kind + (f'_limit{a.limit}' if a.limit else ''))
    leak = leak_checker(not a.no_leak_check)
    paths = build_cache(sources, cache, kind, dev, leak, a.max_seconds, a.limit, log)
    if real:
        real_paths = build_cache(real, cache, kind, dev, leak, a.max_seconds, a.limit, log) + real_paths
    clips = Clips(paths, real_paths=real_paths)
    norm_t = (torch.zeros(1), torch.ones(1))
    stats = None
    if is_mel(kind):
        stats = mel_stats(clips)
        norm_t = (torch.tensor(stats['mean']), torch.tensor(stats['std']))
    train_b = Batches(clips, clips.train_ids, int(a.batch_seconds * fps), a.seed, real_ids=clips.real_train_ids, real_frac=a.real_frac)
    val_sets = {'val': Batches(clips, clips.val_ids, int(a.batch_seconds * fps), 0)}
    if a.real_frac:
        val_sets['val_real'] = Batches(clips, clips.real_val_ids, int(a.batch_seconds * fps), 0)
    hours = clips.lens[clips.train_ids].sum() / fps / 3600
    log(f'[{run}] data: {len(clips.train_ids)} train clips ({hours:.1f} h), {len(clips.val_ids)} val, '
        f'{len(train_b.batches)} batches/epoch')
    if a.real_frac:
        log(f'[{run}] real speech: {a.real_frac:.0%} of the audio, from {len(clips.real_train_ids)} clips '
            f'({clips.lens[clips.real_train_ids].sum() / fps / 3600:.1f} h), {len(clips.real_val_ids)} val')

    cfg = V.get_config(kind, a.preset, canon=a.canon, mhc_lanes=a.mhc_lanes, ctc_weight=a.ctc_weight, input_noise=a.input_noise,
                       backbone_text_drop=a.backbone_text_drop, flow_repeats=a.flow_repeats,
                       **({} if a.cond_drop is None else dict(cond_drop=a.cond_drop)))
    model = V.MODELS[kind](cfg).to(dev)
    n_params = V.count_params(model)
    muon_g, adamw_g = V.get_muon_param_groups(model, a.lr, a.muon_lr, a.wd)
    log(f'[{run}] opt {a.opt} canon {a.canon} mhc_lanes {a.mhc_lanes} ctc_weight {a.ctc_weight} input_noise {a.input_noise} '
        f'cond_drop {cfg.cond_drop} backbone_text_drop {a.backbone_text_drop} flow_repeats {a.flow_repeats}')
    log(f'[{run}] params {n_params / 1e6:.1f}M | {a.opt} {sum(p.numel() for p in muon_g[0]["params"]) / 1e6:.1f}M '
        f'({len(muon_g[0]["params"])} matrices), AdamW {sum(p.numel() for g in adamw_g for p in g["params"]) / 1e6:.1f}M')
    opts = V.build_optimizers(model, a.lr, a.muon_lr, a.wd, fused=dev == 'cuda', opt=a.opt)
    base_lr = [[g['lr'] for g in o.param_groups] for o in opts]
    ema = EMA(model, a.ema)
    bf16 = dev == 'cuda' and torch.cuda.get_device_capability()[0] >= 8
    autocast = lambda: torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16) if dev == 'cuda' else contextlib.nullcontext()

    ck, setup = f'{a.out}/{run}_resume.pt', dict(cfg=V.config_to_dict(cfg), opt=a.opt, real_frac=a.real_frac)
    def filled(s):                                          # a checkpoint from before a setting existed ran with its default
        return {'real_frac': 0.0, **s, 'cfg': V.config_from_dict(s['cfg'])}
    start, hist, seen_s, minutes0 = 0, [], 0.0, 0.0
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev, weights_only=False)
        if filled(st.get('setup', setup)) != filled(setup):
            raise SystemExit(f'{ck} was made with other settings ({st["setup"]}); use another --run name or delete it')
        model.load_state_dict(st['model']); ema.shadow = st['ema']
        for o, s in zip(opts, st['opts']):
            o.load_state_dict(s)
        start, hist, seen_s, minutes0 = st['step'], st['hist'], st['seen_s'], st['minutes']
        train_b.rng.bit_generator.state = st['rng']; train_b.epoch = st['epoch']; train_b.plan(); train_b.ptr = st['ptr']
        torch.set_rng_state(st['torch_rng'].cpu())              # map_location moved it to the GPU
        log(f'[{run}] resumed at step {start}')

    @torch.no_grad()
    def evaluate(n=20):
        parts = {}
        with ema.applied(model):
            model.eval()
            for name, val_b in val_sets.items():
                g = torch.Generator(device=dev).manual_seed(1234)   # same noise every eval: comparable flow losses
                for ids in val_b.batches[:n]:
                    with autocast():
                        out = run_model(model, kind, *collate(clips, ids, kind, norm_t, dev), generator=g)
                    for key, v in out.items():
                        parts.setdefault(f'{name}_{key}', []).append(float(v.float().mean()))
            model.train()
        return {k: float(np.mean(v)) for k, v in parts.items()}

    def snapshot(step):
        """pick25 with the EMA weights -> {pick25_wer, ...}."""
        with ema.applied(model):
            s = score(model, synth, judge, dev, 25, a.speaker, a.cfg_scale, a.out, f'{run}_step{step:05d}', 'pick25', temp=a.temp)
        log(f"[{run}] pick25 at step {step}: WER {s['wer']:.1%} CER {s['cer']:.1%} UTMOS {s['utmos']:.2f} "
            f"pauses {s['pauses']:.2f} cps {s['cps']:.1f}")
        return {f'pick25_{k}': s[k] for k in ('wer', 'cer', 'utmos', 'pauses', 'cps')}

    def save_ckpt(step, t0):
        st = dict(setup=setup, model=model.state_dict(), ema=ema.shadow, opts=[o.state_dict() for o in opts], step=step, hist=hist,
                  seen_s=seen_s, minutes=minutes0 + (time.time() - t0) / 60, rng=train_b.rng.bit_generator.state,
                  epoch=train_b.epoch, ptr=train_b.ptr, torch_rng=torch.get_rng_state())
        torch.save(st, ck + '.part'); os.replace(ck + '.part', ck)

    synth = judge = None
    if a.eval_wer_every:                                        # before the first step: a missing judge must not cost GPU time
        with torch.random.fork_rng():
            synth, judge = Synth(kind, norm_t, dev, a.vocoder), Judge(dev, a.whisper, log)
    t0, recent = time.time(), []
    model.train()
    for step in range(start, a.steps):
        f = wsd_factor(step, a.steps, a.warmup, a.decay_frac, a.min_lr_frac)
        for o, bl in zip(opts, base_lr):
            for g, l0 in zip(o.param_groups, bl):
                g['lr'] = l0 * f
        ids = train_b.next()
        batch, feat, fmask = collate(clips, ids, kind, norm_t, dev)
        with autocast():
            out = run_model(model, kind, batch, feat, fmask)
        for o in opts:
            o.zero_grad(set_to_none=True)
        out['loss'].backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        for o in opts:
            o.step()
        ema.update(model, step)
        seen_s += float(fmask.sum()) / fps
        recent.append({k: float(v.detach().float().mean()) for k, v in out.items()}); recent = recent[-50:]
        if (step + 1) % a.log_every == 0:
            mean = {k: np.mean([r[k] for r in recent]) for k in recent[-1]}
            log(f'[{run}] step {step + 1}/{a.steps} ' + ' '.join(f'{k} {v:.4f}' for k, v in mean.items()) +
                f' gn {float(gn):.2f} lr x{f:.3f} | {(minutes0 * 60 + time.time() - t0) / 60:.1f} min | audio seen {seen_s / 3600:.1f} h')
        snap = {}
        if a.eval_wer_every and (step + 1) % a.eval_wer_every == 0:
            t_snap = time.time()
            snap = snapshot(step + 1)
            t0 += time.time() - t_snap                          # `minutes` = training only
        if a.save_every and (step + 1) % a.save_every == 0:
            os.makedirs(f'{a.out}/ckpts', exist_ok=True)
            with ema.applied(model):
                snap_w = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in model.state_dict().items()}
            sp = f'{a.out}/ckpts/{run}_step{step + 1:05d}.pt'
            torch.save(dict(model=snap_w, cfg=V.config_to_dict(cfg), kind=kind, preset=a.preset, mel_norm=stats,
                            step=step + 1, args=vars(a)), sp + '.part')
            os.replace(sp + '.part', sp)
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            e = evaluate()
            tr = {k: float(np.mean([r[k] for r in recent])) for k in recent[-1]}
            before = [h['val_loss'] for h in hist if 'val_loss' in h]
            k = 'flow' if 'flow' in tr else 'loss'
            e.update({f'gap_{k}': round(e[f'val_{k}'] - tr[k], 4)}, delta_val=round(e['val_loss'] - before[-1], 4) if before else None)
            e.update(snap, step=step + 1, minutes=minutes0 + (time.time() - t0) / 60, audio_h=seen_s / 3600, train=tr)
            hist.append(e)
            save_ckpt(step + 1, t0)
            log(f'[{run}] eval ' + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()}))
            if a.samples:
                synth = synth or Synth(kind, norm_t, dev, a.vocoder)
                with ema.applied(model):
                    wavs = synth(model, DEMO, a.speaker, a.cfg_scale, temp=a.temp)
                os.makedirs(f'{a.out}/wav', exist_ok=True)
                for i, w in enumerate(wavs):
                    lab.save_wav(f'{a.out}/wav/{run}_step{step + 1:05d}_{i}.wav', w)
        elif snap:
            hist.append(dict(snap, step=step + 1, minutes=minutes0 + (time.time() - t0) / 60, audio_h=seen_s / 3600))

    with ema.applied(model):
        final = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save(dict(model=final, cfg=V.config_to_dict(cfg), kind=kind, preset=a.preset, mel_norm=stats, args=vars(a)),
               f'{a.out}/{run}.pt.part')
    os.replace(f'{a.out}/{run}.pt.part', f'{a.out}/{run}.pt')
    result = dict(run=run, model=kind, preset=a.preset, **setup, params=n_params, train_hours=float(hours), steps=a.steps,
                  batch_seconds=a.batch_seconds,
                  minutes=minutes0 + (time.time() - t0) / 60, hist=hist)
    if a.score:
        for o in opts:
            o.state.clear()
        del opts
        free_cuda(dev)
        synth, judge = synth or Synth(kind, norm_t, dev, a.vocoder), judge or Judge(dev, a.whisper, log)
        with ema.applied(model):
            result['score'] = score(model, synth, judge, dev, a.score, a.speaker, a.cfg_scale, a.out, run, a.split, a.allow_held, a.temp)
        s = result['score']
        log(f"[{run}] score {s['split']} ({s['n']}) WER {s['wer']:.1%} CER {s['cer']:.1%} UTMOS {s['utmos']:.2f} "
            f"pauses {s['pauses']:.2f} cps {s['cps']:.1f} RTF {s['gen_rtf']:.3f}")
    res_path = f'{a.out}/results_v4.json'
    allres = json.load(open(res_path)) if os.path.exists(res_path) else {}
    allres[run] = result
    json.dump(allres, open(res_path + '.part', 'w'), ensure_ascii=False, indent=1); os.replace(res_path + '.part', res_path)
    if os.path.exists(ck):
        os.remove(ck)
    return model, result


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, choices=list(V.MODELS))
    ap.add_argument('--preset', default='small', choices=['tiny', 'small', 'large'])
    ap.add_argument('--run', help='run name (default <model>_<preset>)')
    ap.add_argument('--alania', type=int, nargs=2, metavar=('FIRST', 'END'))
    ap.add_argument('--wavdir'); ap.add_argument('--manifest')
    ap.add_argument('--issai', type=float, default=0.0, metavar='HOURS', help='real speech: this many clean hours of the ISSAI corpus')
    ap.add_argument('--issai_dir', help='real speech filtered earlier: wavs + metadata.jsonl, or feature shards')
    ap.add_argument('--extra_wavdir', help='more real recordings, same layout as --wavdir')
    ap.add_argument('--real_frac', '--extra_weight', type=float, default=None, help='share of real speech in the audio of an epoch (default 0.2)')
    ap.add_argument('--speaker', type=int, default=lab.MALE, help='speaker id for sources without one, and for scoring')
    ap.add_argument('--limit', type=int, default=0, help='clips per source (0 = all)')
    ap.add_argument('--max_seconds', type=float, default=16.0)
    ap.add_argument('--cache', default='/content/cache_v4' if os.path.exists('/content') else os.path.join(os.path.dirname(HERE), 'runs', 'cache_v4'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--batch_seconds', type=float, default=320.0, help='audio per batch, padding included')
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--muon_lr', type=float, default=0.02)
    ap.add_argument('--opt', default='muon', choices=list(V.HIDDEN_OPTS), help='optimiser of the hidden matrices')
    ap.add_argument('--wd', type=float, default=0.1); ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--warmup', type=int, default=300)
    ap.add_argument('--decay_frac', type=float, default=0.2); ap.add_argument('--min_lr_frac', type=float, default=0.0)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--canon', action='store_true', help='Canon layers: a depthwise conv before self-attention and MLP')
    ap.add_argument('--mhc_lanes', type=int, default=1, help='residual lanes of the main trunk (1 = off, 4 = mHC)')
    ap.add_argument('--ctc_weight', type=float, default=0.0, help='auxiliary character CTC loss (Mel models)')
    ap.add_argument('--backbone_text_drop', type=float, default=0.0,
                    help='ar_flow: hide the text from the backbone for this share of utterances; guidance becomes h(text) vs h(no text)')
    ap.add_argument('--cond_drop', type=float, default=None, help="guidance dropout of the model's own condition (default 0.1)")
    ap.add_argument('--flow_repeats', type=int, default=1, help='ar_flow: noise draws of the flow head per patch and step')
    ap.add_argument('--input_noise', type=float, default=0.0, help='ar_flow: noise on the teacher-forced Mel patches')
    ap.add_argument('--log_every', type=int, default=100); ap.add_argument('--eval_every', type=int, default=1000)
    ap.add_argument('--save_every', type=int, default=0, help='save compact bf16 EMA milestone checkpoint to <out>/ckpts/ every N steps (0 = off)')
    ap.add_argument('--eval_wer_every', type=int, default=0, help='speak and judge pick25 every N steps (0 = off)')
    ap.add_argument('--samples', action='store_true', help='write demo wavs at every eval')
    ap.add_argument('--score', type=int, default=0, help='sentences of --split to score at the end (0 = skip)')
    ap.add_argument('--split', default='pick', choices=bench.SPLITS, help='Freya-TR-Eval split for --score')
    ap.add_argument('--allow_held', action='store_true', help='final numbers only: allow --split held / full')
    ap.add_argument('--cfg_scale', type=float, default=2.0)
    ap.add_argument('--temp', type=float, default=None, help='sampling temperature (default 0.7 for the Mel models, 0.8 for dual_ar_mimi16)')
    ap.add_argument('--whisper', default='large-v3', help='faster-whisper judge (lab.py uses large-v3)')
    ap.add_argument('--vocoder', default='auto', help='auto | vocos | vocos_lite | griffinlim')
    ap.add_argument('--no_leak_check', action='store_true', help='only for offline smoke runs')
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)
    try:
        bench.check_split(a.split, a.allow_held)
    except PermissionError as e:
        ap.error(str(e))
    if a.mhc_lanes < 1:
        ap.error('--mhc_lanes must be at least 1')
    if a.ctc_weight and a.model == 'dual_ar_mimi16':
        ap.error('--ctc_weight is for the Mel models')
    if a.model != 'ar_flow' and (a.input_noise or a.backbone_text_drop or a.flow_repeats != 1):
        ap.error('--input_noise, --backbone_text_drop and --flow_repeats are for ar_flow')
    if a.flow_repeats < 1:
        ap.error('--flow_repeats must be at least 1')
    if not (0 <= a.backbone_text_drop < 1 and 0 <= (a.cond_drop or 0) < 1):
        ap.error('--backbone_text_drop and --cond_drop are shares in [0, 1)')
    if a.cond_drop == 0 and not a.backbone_text_drop and a.cfg_scale != 1.0:
        ap.error('without --cond_drop or --backbone_text_drop no unconditional model is trained: use --cfg_scale 1')
    if a.eval_wer_every < 0:
        ap.error('--eval_wer_every must be 0 or more')
    has_real = bool(a.issai or a.issai_dir or a.extra_wavdir)
    if a.real_frac is None:
        a.real_frac = 0.2 if has_real else 0.0
    if not 0 <= a.real_frac < 1 or bool(a.real_frac) != has_real:
        ap.error('--real_frac is a share in (0, 1) and goes with --issai, --issai_dir or --extra_wavdir')
    if a.temp is None:
        a.temp = default_temp(a.model)
    a.out = a.out or default_out()
    for k in ('wavdir', 'issai_dir', 'extra_wavdir'):
        if getattr(a, k):
            setattr(a, k, os.path.expanduser(getattr(a, k)))
    return a


def main(argv=None):
    a = parse_args(argv)
    if a.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    os.makedirs(a.out, exist_ok=True)
    logf = open(f'{a.out}/{a.run or a.model + "_" + a.preset}.log', 'a')

    def log(m):
        print(m, flush=True); logf.write(m + '\n'); logf.flush()

    log(f'== {time.strftime("%Y-%m-%d %H:%M")} {" ".join(sys.argv[1:] if argv is None else argv)} | out {a.out}')
    return train(a, log)


if __name__ == '__main__':
    main()
