"""Freya SFT v2 MMS Forced-Alignment Short-Utterance Miner.

Mines clean 1–3 word short utterances (0.35 s <= dur <= 1.60 s) from Alperen's longer
recordings (real + distilled) using `torchaudio.pipelines.MMS_FA` forced alignment with
Turkish -> ASCII romanization, adding 60 ms natural context padding + edge fade, and
filtering clipped, silent, low-confidence, or eval-leaking spans.

Outputs `<out>/<span_id>.wav` + `<out>/metadata.jsonl` directly compatible with
`exp/lab_v4_codec.py --wavdir` / `--manifest` for Stage-3 Short-Utterance SFT.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import glob
import json
import os
import re
import sys
import unicodedata
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pipeline.core import LeakCheck, ME, device as core_device, plain, resample  # noqa: E402
from pipeline.distill_v2 import build_leak_check  # noqa: E402
from src.common import encode_text  # noqa: E402

MMS_SR = 16000
DEFAULT_MIN_WORDS = 1
DEFAULT_MAX_WORDS = 3
DEFAULT_MIN_DUR_S = 0.35
DEFAULT_MAX_DUR_S = 1.60
DEFAULT_PAD_MS = 60.0
DEFAULT_FADE_MS = 10.0
DEFAULT_MIN_SCORE = 0.45
DEFAULT_MIN_MEAN_SCORE = 0.55
DEFAULT_MAX_GAP_S = 0.35
DEFAULT_MIN_DBFS = -40.0
DEFAULT_MIN_PEAK = 0.01
DEFAULT_MAX_CLIP_FRAC = 0.001
DEFAULT_MAX_PER_PHRASE = 5


# ---------------------------------------------------------------- Turkish -> ASCII romanizer for MMS_FA
_TR_UPPER_MAP = {
    'İ': 'i',
    'I': 'i',   # dotless I -> ı -> ASCII i for MMS_FA
    'Ç': 'c',
    'Ğ': 'g',
    'Ö': 'o',
    'Ş': 's',
    'Ü': 'u',
    'Â': 'a',
    'Î': 'i',
    'Û': 'u',
}
_TR_LOWER_MAP = str.maketrans({
    'ç': 'c',
    'ğ': 'g',
    'ı': 'i',
    'ö': 'o',
    'ş': 's',
    'ü': 'u',
    'â': 'a',
    'î': 'i',
    'û': 'u',
})
_NON_ASCII_LETTERS = re.compile(r'[^a-z]+')
_EDGE_PUNCT = re.compile(r"^[\s\"'“”‘’(\[{—–\-]+|[\s\"'“”‘’)\]}.,!?;:—–\-]+$")


def romanize_tr_word(word: str) -> str:
    """Convert one Turkish word to lowercase ASCII compatible with `torchaudio.pipelines.MMS_FA`.

    Handles Turkish dotted/dotless `İ`/`I` cleanly before lowercasing:
      ç->c, ğ->g, ı->i, ö->o, ş->s, ü->u, â->a, î->i, û->u.
    """
    s = unicodedata.normalize('NFC', str(word))
    s = ''.join(_TR_UPPER_MAP.get(ch, ch) for ch in s).lower().translate(_TR_LOWER_MAP)
    # Strip combining marks (e.g. stray dot-above after decomposition) and non-ASCII letters
    s = unicodedata.normalize('NFKD', s)
    s = ''.join(ch for ch in s if not unicodedata.combining(ch))
    return _NON_ASCII_LETTERS.sub('', s)


def tokenize_and_romanize_tr(text: str) -> tuple[list[str], list[str]]:
    """Split Turkish text into aligned `(display_words, ascii_mms_words)` lists.

    Punctuation-only tokens are skipped; original Turkish diacritics are preserved in
    `display_words` while `ascii_mms_words` contains pure `[a-z]+` tokens for MMS_FA.
    """
    orig_words: list[str] = []
    rom_words: list[str] = []
    for raw in str(text).split():
        cleaned = _EDGE_PUNCT.sub('', raw)
        rom = romanize_tr_word(cleaned)
        if not rom:
            continue
        orig_words.append(cleaned or raw)
        rom_words.append(rom)
    return orig_words, rom_words


def romanize_tr(text: str) -> str:
    """Romanize a full Turkish string into space-separated MMS_FA-compatible ASCII words."""
    _, rom = tokenize_and_romanize_tr(text)
    return ' '.join(rom)


# ---------------------------------------------------------------- alignment interface & MMS_FA wrapper
@dataclasses.dataclass(frozen=True)
class WordSpan:
    word: str
    rom: str
    start_s: float
    end_s: float
    score: float


AlignerFn = Callable[[np.ndarray, Sequence[str], Sequence[str]], list[WordSpan]]


class MMSForcedAligner:
    """Wrapper around `torchaudio.pipelines.MMS_FA` producing word-level `WordSpan`s.

    Lazy-imports `torch` and `torchaudio` inside `__init__` so offline tests never need
    torchaudio or network downloads.
    """

    def __init__(self, device: str = 'auto'):
        import torch
        import torchaudio

        self.dev = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
        bundle = torchaudio.pipelines.MMS_FA
        self.model = bundle.get_model().to(self.dev).eval()
        self.tokenizer = bundle.get_tokenizer()
        self.aligner = bundle.get_aligner()
        self.sample_rate = int(bundle.sample_rate)

    def __call__(self, wav_16k: np.ndarray, words: Sequence[str], rom_words: Sequence[str]) -> list[WordSpan]:
        import torch

        if not rom_words or len(wav_16k) == 0:
            return []
        x = torch.from_numpy(np.asarray(wav_16k, dtype=np.float32))[None].to(self.dev)
        with torch.inference_mode():
            emission, _ = self.model(x)
        tokens = self.tokenizer(list(rom_words))
        token_spans = self.aligner(emission[0].cpu(), tokens)
        n_frames = max(1, int(emission.shape[1]))
        sec_per_frame = (len(wav_16k) / self.sample_rate) / n_frames

        out: list[WordSpan] = []
        for orig, rom, spans in zip(words, rom_words, token_spans):
            if not spans:
                continue
            start_s = float(spans[0].start * sec_per_frame)
            end_s = float(spans[-1].end * sec_per_frame)
            total_frames = sum(max(1, sp.end - sp.start) for sp in spans)
            score = float(sum(sp.score * max(1, sp.end - sp.start) for sp in spans) / max(1, total_frames))
            out.append(WordSpan(word=orig, rom=rom, start_s=start_s, end_s=end_s, score=score))
        return out


# ---------------------------------------------------------------- span slicing & audio quality checks
def slice_with_natural_pad(
    wav: np.ndarray,
    sr: int,
    start_s: float,
    end_s: float,
    pad_ms: float = DEFAULT_PAD_MS,
    fade_ms: float = DEFAULT_FADE_MS,
) -> np.ndarray:
    """Slice `[start_s - pad, end_s + pad]` using real surrounding audio context + smooth edge fade.

    If the utterance edge is closer than `pad_ms`, pads only the missing remainder with quiet zeros
    and applies a raised-cosine edge fade (`fade_ms`) to prevent boundary clicks.
    """
    x = np.asarray(wav, dtype=np.float32)
    pad_samp = int(round((pad_ms / 1000.0) * sr))
    i0 = int(round(start_s * sr)) - pad_samp
    i1 = int(round(end_s * sr)) + pad_samp

    left_pad = max(0, -i0)
    right_pad = max(0, i1 - len(x))
    seg = x[max(0, i0):min(len(x), i1)].copy()
    if left_pad or right_pad:
        seg = np.pad(seg, (left_pad, right_pad), mode='constant')

    fade_n = min(int(round((fade_ms / 1000.0) * sr)), len(seg) // 4)
    if fade_n > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        seg[:fade_n] *= ramp
        seg[-fade_n:] *= ramp[::-1]
    return seg.astype(np.float32)


def span_audio_ok(
    seg: np.ndarray,
    *,
    min_dbfs: float = DEFAULT_MIN_DBFS,
    min_peak: float = DEFAULT_MIN_PEAK,
    max_clip_frac: float = DEFAULT_MAX_CLIP_FRAC,
) -> tuple[bool, str | None, float]:
    """Check extracted span audio for silence or clipping -> (ok, reason, rms_dbfs)."""
    if len(seg) == 0:
        return False, 'empty', -120.0
    rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-12))
    dbfs = float(20.0 * np.log10(max(rms, 1e-10)))
    peak = float(np.max(np.abs(seg)))
    if peak < min_peak or dbfs < min_dbfs:
        return False, 'silent', dbfs
    if float(np.mean(np.abs(seg) >= 0.999)) > max_clip_frac:
        return False, 'clipped', dbfs
    return True, None, dbfs


def extract_spans_from_alignment(
    wav: np.ndarray,
    sr: int,
    word_spans: Sequence[WordSpan],
    *,
    min_words: int = DEFAULT_MIN_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    min_dur_s: float = DEFAULT_MIN_DUR_S,
    max_dur_s: float = DEFAULT_MAX_DUR_S,
    pad_ms: float = DEFAULT_PAD_MS,
    fade_ms: float = DEFAULT_FADE_MS,
    min_score: float = DEFAULT_MIN_SCORE,
    min_mean_score: float = DEFAULT_MIN_MEAN_SCORE,
    max_gap_s: float = DEFAULT_MAX_GAP_S,
    min_dbfs: float = DEFAULT_MIN_DBFS,
    min_peak: float = DEFAULT_MIN_PEAK,
    max_clip_frac: float = DEFAULT_MAX_CLIP_FRAC,
    leak: LeakCheck | None = None,
) -> tuple[list[dict[str, Any]], collections.Counter[str]]:
    """Enumerate valid 1–3 word short spans from one aligned utterance."""
    kept: list[dict[str, Any]] = []
    rejected: collections.Counter[str] = collections.Counter()
    n = len(word_spans)

    for i in range(n):
        for wlen in range(min_words, max_words + 1):
            j = i + wlen
            if j > n:
                break
            chunk = word_spans[i:j]
            if any(sp.end_s <= sp.start_s for sp in chunk):
                rejected['bad_timestamps'] += 1
                continue
            if any(sp.score < min_score for sp in chunk):
                rejected['low_confidence'] += 1
                continue
            mean_score = float(np.mean([sp.score for sp in chunk]))
            if mean_score < min_mean_score:
                rejected['low_confidence'] += 1
                continue
            if any((chunk[k + 1].start_s - chunk[k].end_s) > max_gap_s for k in range(len(chunk) - 1)):
                rejected['internal_gap'] += 1
                continue

            raw_start = float(chunk[0].start_s)
            raw_end = float(chunk[-1].end_s)
            if (raw_end - raw_start) < 0.15:
                rejected['too_short_raw'] += 1
                continue

            seg = slice_with_natural_pad(wav, sr, raw_start, raw_end, pad_ms=pad_ms, fade_ms=fade_ms)
            dur_s = len(seg) / sr
            if dur_s < min_dur_s:
                rejected['too_short'] += 1
                continue
            if dur_s > max_dur_s:
                rejected['too_long'] += 1
                continue

            text = ' '.join(sp.word for sp in chunk).strip()
            if not text:
                rejected['empty_text'] += 1
                continue
            if leak is not None and leak.hit(text):
                rejected['eval_leak'] += 1
                continue

            ok_audio, why_audio, dbfs = span_audio_ok(
                seg,
                min_dbfs=min_dbfs,
                min_peak=min_peak,
                max_clip_frac=max_clip_frac,
            )
            if not ok_audio:
                rejected[str(why_audio)] += 1
                continue

            kept.append(
                dict(
                    text=text,
                    rom=' '.join(sp.rom for sp in chunk),
                    words=wlen,
                    start_s=round(raw_start, 4),
                    end_s=round(raw_end, 4),
                    dur_s=round(dur_s, 4),
                    score=round(mean_score, 4),
                    rms_dbfs=round(dbfs, 2),
                    wav=seg,
                    sr=sr,
                )
            )
    return kept, rejected


# ---------------------------------------------------------------- directory loader & corpus miner
def iter_utterances(in_dirs: Sequence[str]) -> Iterable[tuple[str, str, np.ndarray, int]]:
    """Yield `(utt_id, text, wav, sr)` from folders with `metadata.jsonl` or paired `*.wav` + `*.txt`."""
    for d in in_dirs:
        meta_path = os.path.join(d, 'metadata.jsonl')
        if os.path.exists(meta_path):
            sent_path = os.path.join(d, 'sentences.json')
            src = {s['id']: s for s in json.load(open(sent_path, encoding='utf-8'))} if os.path.exists(sent_path) else {}
            with open(meta_path, encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    uid = str(r.get('id') or r.get('key'))
                    wav_path = r.get('audio') or os.path.join(d, f'{uid}.wav')
                    text = r.get('text') or (src[uid]['text'] if uid in src else '')
                    if not text or not os.path.exists(wav_path):
                        continue
                    wav, sr = sf.read(wav_path, dtype='float32', always_2d=True)
                    yield uid, text, wav.mean(1), int(sr)
        else:
            for wav_path in sorted(glob.glob(os.path.join(d, '*.wav'))):
                stem = os.path.splitext(os.path.basename(wav_path))[0]
                txt_path = os.path.join(d, f'{stem}.txt')
                if not os.path.exists(txt_path):
                    continue
                text = open(txt_path, encoding='utf-8').read().strip()
                if not text:
                    continue
                wav, sr = sf.read(wav_path, dtype='float32', always_2d=True)
                yield stem, text, wav.mean(1), int(sr)


def _flush_short_vae_shard(
    vae_dir: str,
    shard_idx: int,
    buf: list[tuple[np.ndarray, np.ndarray, int]],
) -> str:
    os.makedirs(vae_dir, exist_ok=True)
    path = os.path.join(vae_dir, f'short_utterances_{shard_idx:04d}.npz')
    tmp = path[:-4] + '.part.npz'
    np.savez(
        tmp,
        feat=np.concatenate([b[0] for b in buf]),
        lens=np.array([len(b[0]) for b in buf], dtype=np.int32),
        text=np.concatenate([b[1] for b in buf]).astype(np.int16),
        text_lens=np.array([len(b[1]) for b in buf], dtype=np.int32),
        speaker=np.array([b[2] for b in buf], dtype=np.int8),
    )
    os.replace(tmp, path)
    return path


def mine_short_utterances(
    utterances: Iterable[tuple[str, str, np.ndarray, int]],
    out_dir: str,
    aligner: AlignerFn,
    *,
    min_words: int = DEFAULT_MIN_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    min_dur_s: float = DEFAULT_MIN_DUR_S,
    max_dur_s: float = DEFAULT_MAX_DUR_S,
    pad_ms: float = DEFAULT_PAD_MS,
    fade_ms: float = DEFAULT_FADE_MS,
    min_score: float = DEFAULT_MIN_SCORE,
    min_mean_score: float = DEFAULT_MIN_MEAN_SCORE,
    max_per_phrase: int = DEFAULT_MAX_PER_PHRASE,
    speaker_tag: int = ME,
    leak: LeakCheck | None = None,
    vae: Any = None,
    shard_clips: int = 500,
    vae_batch: int = 16,
) -> dict[str, Any]:
    """Mine 1–3 word short utterances from `(utt_id, text, wav, sr)` into `out_dir`.

    When `vae` (e.g. `AudioVAE2`) is provided, also writes `<out_dir>/audiovae2/short_utterances_0000.npz`
    feature shards (`feat/lens/text/text_lens/speaker`, float16) directly consumable by
    `exp/posttrain_v4.py --stage short_sft` and `exp/lab_v4_codec.py`.
    """
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, 'metadata.jsonl')
    vae_dir = os.path.join(out_dir, 'audiovae2')
    vae_wait: list[tuple[np.ndarray, int, list[int], int]] = []
    vae_buf: list[tuple[np.ndarray, np.ndarray, int]] = []
    vae_shards: list[str] = []

    def _encode_vae_wait() -> None:
        if not vae_wait or vae is None:
            return
        # Group by sample rate so mixed-SR inputs (e.g., 24 kHz + 48 kHz) encode accurately
        by_sr: dict[int, list[int]] = collections.defaultdict(list)
        for idx, (_, sr_i, _, _) in enumerate(vae_wait):
            by_sr[sr_i].append(idx)
        encoded: list[tuple[np.ndarray, np.ndarray, int] | None] = [None] * len(vae_wait)
        for sr_i, idxs in by_sr.items():
            wavs_i = [vae_wait[k][0] for k in idxs]
            zs = vae.encode_batch(wavs_i, sr=sr_i)
            for k, z in zip(idxs, zs):
                arr = z.detach().cpu().numpy() if hasattr(z, 'detach') else np.asarray(z)
                _, _, ids_k, spk_k = vae_wait[k]
                encoded[k] = (arr.astype(np.float16), np.asarray(ids_k, dtype=np.int16), int(spk_k))
        vae_buf.extend(item for item in encoded if item is not None)
        vae_wait.clear()

    phrase_counts: collections.Counter[str] = collections.Counter()
    rejected: collections.Counter[str] = collections.Counter()
    n_utts = 0
    n_kept = 0
    total_s = 0.0
    word_hist: collections.Counter[int] = collections.Counter()

    with open(meta_path, 'w', encoding='utf-8') as mf:
        for uid, text, wav, sr in utterances:
            n_utts += 1
            words, rom_words = tokenize_and_romanize_tr(text)
            if not rom_words:
                rejected['no_words'] += 1
                continue
            wav_16k = resample(wav, sr, MMS_SR)
            aligned = aligner(wav_16k, words, rom_words)
            if not aligned:
                rejected['align_failed'] += 1
                continue

            spans, rej = extract_spans_from_alignment(
                wav,
                sr,
                aligned,
                min_words=min_words,
                max_words=max_words,
                min_dur_s=min_dur_s,
                max_dur_s=max_dur_s,
                pad_ms=pad_ms,
                fade_ms=fade_ms,
                min_score=min_score,
                min_mean_score=min_mean_score,
                leak=leak,
            )
            rejected.update(rej)
            # Prefer highest-confidence spans first when enforcing phrase diversity cap
            spans.sort(key=lambda sp: -sp['score'])
            for sp in spans:
                phrase_key = plain(sp['text'])
                if max_per_phrase and phrase_counts[phrase_key] >= max_per_phrase:
                    rejected['phrase_cap'] += 1
                    continue
                phrase_counts[phrase_key] += 1

                span_id = f'{uid}_s{n_kept:05d}_w{sp["words"]}'
                wav_path = os.path.join(out_dir, f'{span_id}.wav')
                sf.write(wav_path, sp['wav'], sp['sr'])

                row = dict(
                    id=span_id,
                    audio=os.path.abspath(wav_path),
                    text=sp['text'],
                    rom=sp['rom'],
                    speaker=int(speaker_tag),
                    source_id=uid,
                    words=int(sp['words']),
                    start_s=sp['start_s'],
                    end_s=sp['end_s'],
                    seconds=sp['dur_s'],
                    dur_s=sp['dur_s'],
                    score=sp['score'],
                    rms_dbfs=sp['rms_dbfs'],
                    sr=int(sp['sr']),
                )
                mf.write(json.dumps(row, ensure_ascii=False) + '\n')
                n_kept += 1
                total_s += sp['dur_s']
                word_hist[int(sp['words'])] += 1

                if vae is not None:
                    ids = encode_text(sp['text'])
                    if ids:
                        vae_wait.append((sp['wav'], int(sp['sr']), ids, int(speaker_tag)))
                        if len(vae_wait) >= vae_batch:
                            _encode_vae_wait()
                        if len(vae_buf) >= shard_clips:
                            vae_shards.append(_flush_short_vae_shard(vae_dir, len(vae_shards), vae_buf))
                            vae_buf.clear()

    if vae is not None:
        _encode_vae_wait()
        if vae_buf:
            vae_shards.append(_flush_short_vae_shard(vae_dir, len(vae_shards), vae_buf))
            vae_buf.clear()
        os.makedirs(vae_dir, exist_ok=True)
        with open(os.path.join(vae_dir, 'short_utterances.complete'), 'w', encoding='utf-8'):
            pass

    report: dict[str, Any] = dict(
        utterances_processed=n_utts,
        spans_kept=n_kept,
        unique_phrases=len(phrase_counts),
        total_seconds=round(total_s, 2),
        word_counts=dict(sorted(word_hist.items())),
        rejected=dict(rejected.most_common()),
    )
    if vae is not None:
        report['audiovae2_dir'] = os.path.abspath(vae_dir)
        report['audiovae2_shards'] = len(vae_shards)
    with open(os.path.join(out_dir, 'report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description='MMS Forced-Alignment Short-Utterance Miner (Freya SFT v2 style)')
    ap.add_argument('--in_dir', nargs='+', required=True, help='One or more folders of (wav, text) utterances')
    ap.add_argument('--out', required=True, help='Output directory for short-utterance WAVs and metadata.jsonl')
    ap.add_argument('--min_words', type=int, default=DEFAULT_MIN_WORDS)
    ap.add_argument('--max_words', type=int, default=DEFAULT_MAX_WORDS)
    ap.add_argument('--min_dur', type=float, default=DEFAULT_MIN_DUR_S)
    ap.add_argument('--max_dur', type=float, default=DEFAULT_MAX_DUR_S)
    ap.add_argument('--pad_ms', type=float, default=DEFAULT_PAD_MS)
    ap.add_argument('--min_score', type=float, default=DEFAULT_MIN_SCORE)
    ap.add_argument('--max_per_phrase', type=int, default=DEFAULT_MAX_PER_PHRASE)
    ap.add_argument('--speaker', type=int, default=ME)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--cache_audiovae2', action='store_true', help='Also write AudioVAE2 (25Hz x 64) latent .npz shards into <out>/audiovae2')
    ap.add_argument('--no_leak_check', action='store_true', help='Skip HF eval LeakCheck (offline mode)')
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    aligner = MMSForcedAligner(device=a.device)
    leak = None if a.no_leak_check else build_leak_check()
    vae = None
    if a.cache_audiovae2:
        from exp.audiovae2 import AudioVAE2
        dev = core_device() if a.device == 'auto' else a.device
        vae = AudioVAE2.from_pretrained(dev)
    report = mine_short_utterances(
        iter_utterances(a.in_dir),
        a.out,
        aligner,
        min_words=a.min_words,
        max_words=a.max_words,
        min_dur_s=a.min_dur,
        max_dur_s=a.max_dur,
        pad_ms=a.pad_ms,
        min_score=a.min_score,
        max_per_phrase=a.max_per_phrase,
        speaker_tag=a.speaker,
        leak=leak,
        vae=vae,
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
