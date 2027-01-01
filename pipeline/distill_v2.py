"""Distillation v2: Alperen voice data pipeline with clip-start, 11-band timbre_z,
natural-pause prosody gates, Best-of-K Naturalness-First ranking, conversational prompt
stratification, AudioVAE2 latent caching (no lossy Mimi-8), and VoxCPM2 rank-32 LoRA prep.

Key fixes over pipeline/distill.py:
  1. Clip-start phantom-syllable gate (`clip_start_ok`) catches VoxCPM2's 74% `ö`-initial
     phantom syllable bug (e.g. `önce -> latte`) that slips past whole-line CER.
  2. 11-band spectral `timbre_z` gate (`exp/timbre.py`) catches spectral coloring that
     WavLM x-vector cosine similarity misses (`max_timbre_z=1.35`).
  3. Natural prosody & pause gate enforces Alperen's real pace band (`14.0–19.8 chars/s`),
     rejects unvoiced or dead-pause (>1.0 s) clips, and requires >=1 internal natural pause
     (>=150 ms) on multi-clause prompts (>=70 chars with `,`, `;`, `—`, `...`). NO WSOLA.
  4. Best-of-K (default K=3) with Naturalness-First ranking: hard intelligibility gate
     (`WER <= 0.06`, `CER <= 0.03`, `clip_start_ok`) with ZERO reward for lower WER inside
     the passing band, so a natural 3–4% WER take beats a robotic 0% WER take.
  5. Saves 48 kHz (or 24 kHz) WAVs + `metadata.jsonl` (directly readable by
     `exp/lab_v4_codec.py --wavdir` and `--manifest`) + optional AudioVAE2 (25 Hz x 64)
     `.npz` latent cache shards.
  6. Stratified conversational prompt selection from `cloud0day3/alania-domain-text-tr`
     with strict `LeakCheck` against Freya-TR-Eval, Antalia-eval, and `me_read/val`.
  7. VoxCPM2 rank-32 LoRA prep (`--prep_lora`) calibrated for Alperen's recordings
     (supports both `me_read` and new conversational recordings, 48 kHz out, 200–400 steps).
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import re
import sys
import tempfile
import time
import zlib
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from exp import timbre as T  # noqa: E402
from pipeline import core  # noqa: E402
from pipeline.core import (  # noqa: E402
    LeakCheck,
    ME,
    SR,
    cer,
    edit_distance,
    freya_sentences,
    level,
    plain,
    resample,
    spoken_forms,
    spoken_text,
    trim,
)
from src.common import encode_text, norm_text  # noqa: E402

# ---------------------------------------------------------------- Alperen real-voice targets
REAL_ALPEREN_CPS = 17.7
REAL_ALPEREN_PITCH_SD_ST = 3.16
REAL_ALPEREN_TIMBRE_Z = 1.16

DEFAULT_MAX_WER = 0.06
DEFAULT_MAX_CER = 0.03
DEFAULT_MAX_START_CER = 0.20
DEFAULT_MAX_TIMBRE_Z = 1.35
DEFAULT_MIN_CPS = 14.0
DEFAULT_MAX_CPS = 19.8
DEFAULT_SHORT_CHAR_THRESHOLD = 20
DEFAULT_MIN_CPS_SHORT = 7.0
DEFAULT_MAX_CPS_SHORT = 23.0
DEFAULT_MAX_DEAD_PAUSE_S = 1.0
DEFAULT_MIN_VOICED = 0.25
DEFAULT_MIN_PITCH_SD_ST = 0.5
DEFAULT_MULTI_CLAUSE_CHARS = 70

CLAUSE_PUNCT_RE = re.compile(r'[,;—–]|\.\.\.|…')
INTERNAL_CLAUSE_RE = re.compile(r'(?:[,;—–:]|\.\.\.|…|[.!?](?=\s+\S))')

# Fallback copy of exp/codec_vs_mel_ceiling.HELD_OUT so offline leak check never misses them
HELD_OUT_ME_VAL = [
    'şimdi bir çözüm sunayım, lütfen bekleyin.',
    'hoş geldin, ne istiyorsun?',
    "mastercard'la ödeme yapmak gerçekten keyifli!",
    'memnuniyet anketi soruları nasıl olmalı?',
    'maksadın hâsıl olması için bir imkanın bulunması lazımdır.',
    "güvenilirlik ile ilgili blockchain'de ilk akla takılan soru kişilerin kendi gizliliği oluyor.",
    "batman'da doğan biri, fethiye'ye taşındı mı?",
    'şu anda on bir otuzdan sonra ilaç verilmemeli.',
]

# ---------------------------------------------------------------- intelligibility & clip-start gates
def wer(ref: str, hyp: str) -> float:
    """Turkish-aware Word Error Rate using pipeline.core.plain + spoken_forms."""
    rw = plain(ref).split()
    if not rw:
        return 0.0
    candidates = {hyp or ''} | spoken_forms(hyp or '')
    best = min(edit_distance(rw, plain(h).split()) for h in candidates)
    return float(best / len(rw))


def clip_start_metrics(
    ref: str,
    hyp: str,
    max_start_cer: float = DEFAULT_MAX_START_CER,
    prefix_chars: int = 6,
) -> dict[str, Any]:
    """Audit the opening word and first `prefix_chars` non-space chars of `hyp` against `ref`.

    Specifically catches VoxCPM2's 74% `ö`-initial phantom-syllable bug (e.g. `önce -> latte`,
    `önce -> la önce`, `özel -> tözel`) that easily slips past whole-line CER on longer lines.
    """
    r_words = plain(ref).split()
    if not r_words:
        return dict(
            ok=True,
            start_cer=0.0,
            word0_cer=0.0,
            prefix_cer=0.0,
            o_initial=False,
            o_onset_ok=True,
            reason=None,
        )

    r_nospace = ''.join(r_words)
    r_w0 = r_words[0]
    w0_len = len(r_w0)
    pref_len = min(prefix_chars, len(r_nospace))
    r_pref = r_nospace[:pref_len]
    o_initial = r_nospace.startswith('ö')

    candidates = {hyp or ''} | spoken_forms(hyp or '')
    best: dict[str, Any] | None = None
    best_key: tuple[bool, float] | None = None

    for h in candidates:
        h_nospace = plain(h).replace(' ', '')
        if not h_nospace:
            w0_cer = 1.0
            p_cer = 1.0
            o_onset_ok = not o_initial
        else:
            w0_cer = edit_distance(r_w0, h_nospace[:w0_len]) / max(1, w0_len)
            p_cer = edit_distance(r_pref, h_nospace[:pref_len]) / max(1, pref_len)
            # For ö-initial references, the first audible char MUST stay 'ö'
            # (catches phantom consonant/syllable insertion like "tözel" or "la önce").
            o_onset_ok = (not o_initial) or (h_nospace[0] == 'ö')
        s_cer = max(w0_cer, p_cer)
        key = (not o_onset_ok, s_cer)
        if best_key is None or key < best_key:
            best_key = key
            ok = bool(o_onset_ok and s_cer <= max_start_cer)
            reason = None
            if not o_onset_ok:
                reason = 'o_initial_phantom'
            elif s_cer > max_start_cer:
                reason = 'clip_start_mismatch'
            best = dict(
                ok=ok,
                start_cer=float(s_cer),
                word0_cer=float(w0_cer),
                prefix_cer=float(p_cer),
                o_initial=o_initial,
                o_onset_ok=o_onset_ok,
                reason=reason,
            )

    assert best is not None
    return best


def clip_start_ok(
    ref: str,
    hyp: str,
    max_start_cer: float = DEFAULT_MAX_START_CER,
    prefix_chars: int = 6,
) -> bool:
    """Return True iff the clip opening matches `ref` without phantom syllables or truncation."""
    return bool(clip_start_metrics(ref, hyp, max_start_cer=max_start_cer, prefix_chars=prefix_chars)['ok'])


# ---------------------------------------------------------------- prosody & natural-pause metrics
def is_multi_clause(text: str, min_chars: int = DEFAULT_MULTI_CLAUSE_CHARS) -> bool:
    """True when `text` is a multi-clause prompt that should contain >=1 natural internal pause."""
    return len(text.strip()) >= min_chars and bool(CLAUSE_PUNCT_RE.search(text))


def expected_pause_count(text: str) -> int:
    """Expected internal natural pauses estimated from punctuation (capped at 3)."""
    n = len(INTERNAL_CLAUSE_RE.findall(text.strip()))
    if is_multi_clause(text):
        n = max(1, n)
    return min(3, n)


def _rms_10ms(w24: np.ndarray, frame_length: int = 1024, hop_length: int = 240) -> np.ndarray:
    """10 ms frame RMS at 24 kHz (matches exp/naturalness.py without requiring librosa)."""
    x = np.asarray(w24, dtype=np.float32)
    pad = frame_length // 2
    xp = np.pad(x, (pad, pad), mode='reflect' if len(x) > pad else 'constant')
    n_frames = 1 + max(0, (len(xp) - frame_length) // hop_length)
    if n_frames <= 0:
        return np.zeros(1, dtype=np.float32)
    idx = np.arange(frame_length)[None, :] + (np.arange(n_frames) * hop_length)[:, None]
    frames = xp[idx]
    return np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12).astype(np.float32)


def _pitch_stats_autocorr(w24: np.ndarray) -> tuple[float, float, float]:
    """Fast autocorrelation pitch tracker -> (pitch_sd_st, voiced_fraction, f0_med_hz)."""
    from scipy.ndimage import median_filter

    y = resample(w24, SR, 8000)
    win, hop = 320, 80  # 40 ms window, 10 ms hop
    if len(y) < win * 2:
        return 0.0, 0.0, 0.0
    starts = np.arange(0, len(y) - win + 1, hop)
    frames = np.stack([y[s:s + win] for s in starts])
    frames = frames - frames.mean(axis=1, keepdims=True)
    energy = (frames ** 2).mean(axis=1)
    y_energy = float((y ** 2).mean()) + 1e-12
    active = energy > 0.05 * y_energy

    ac = np.fft.irfft(np.abs(np.fft.rfft(frames, 1024)) ** 2)[:, :win]
    ac = ac / (ac[:, :1] + 1e-12) / (1.0 - np.arange(win) / win)
    lo, hi = 8000 // 400, 8000 // 60
    seg = ac[:, lo:hi]
    # Keep only true local maxima (never the falling lag-0 main lobe edge)
    peaks = np.full_like(seg, -np.inf)
    is_peak = (seg[:, 1:-1] > seg[:, :-2]) & (seg[:, 1:-1] >= seg[:, 2:])
    peaks[:, 1:-1] = np.where(is_peak, seg[:, 1:-1], -np.inf)
    best = peaks.max(axis=1)
    # Pick the strongest peak (or first peak within 95% of strongest to avoid subharmonic doubling)
    k = np.argmax(peaks >= 0.95 * best[:, None], axis=1)
    vflag = active & np.isfinite(best) & (best > 0.45)
    voiced = float(vflag.mean()) if len(vflag) else 0.0
    f0 = 8000.0 / (k[vflag] + lo)
    if len(f0) < 5:
        return 0.0, voiced, float(np.median(f0)) if len(f0) else 0.0
    # Smooth isolated single-frame octave glitches with a 5-frame median filter
    f0_smooth = median_filter(f0, size=min(5, len(f0)))
    med = float(np.median(f0_smooth))
    st = 12.0 * np.log2(f0_smooth / med)
    # Clip extreme octave outliers (> +/- 11 st) before computing SD
    st = st[np.abs(st) <= 11.0]
    if len(st) < 5:
        return 0.0, voiced, med
    return float(np.std(st)), voiced, med


def measure_prosody(
    wav: np.ndarray,
    sr: int,
    text: str,
    pause_min_s: float = 0.15,
    use_pyin: bool = False,
) -> dict[str, float | int]:
    """Measure pace, internal natural pauses (>=150 ms), max dead pause, pitch SD (st), and voiced share."""
    w24 = resample(np.asarray(wav, dtype=np.float32), sr, SR)
    rms = _rms_10ms(w24)
    rmax = float(rms.max()) if len(rms) else 0.0
    if rmax < 1e-5:
        return {}
    thresh = 0.1 * rmax
    on = np.where(rms > thresh)[0]
    if len(on) == 0:
        return {}
    core_low = rms[on[0]:on[-1] + 1] < thresh
    runs: list[int] = []
    cur = 0
    for is_low in core_low:
        if is_low:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)

    pause_frames = [r for r in runs if r * 0.01 >= pause_min_s]
    dur_s = float((on[-1] - on[0] + 1) * 0.01)
    n_chars = len(norm_text(text))
    cps = float(n_chars / max(dur_s, 1e-3))

    if use_pyin:
        import librosa
        f0, vflag, _ = librosa.pyin(w24, fmin=60, fmax=400, sr=SR, frame_length=1024, hop_length=240)
        v = f0[vflag & ~np.isnan(f0)]
        st = 12.0 * np.log2(v / np.median(v)) if len(v) > 5 else np.array([0.0])
        pitch_sd_st = float(np.std(st))
        voiced = float(vflag.mean()) if len(vflag) else 0.0
        f0_med = float(np.median(v)) if len(v) else 0.0
    else:
        pitch_sd_st, voiced, f0_med = _pitch_stats_autocorr(w24)

    return dict(
        pauses=int(len(pause_frames)),
        pause_s=float(sum(pause_frames) * 0.01),
        max_pause_s=float(max(pause_frames) * 0.01) if pause_frames else 0.0,
        dur_s=dur_s,
        chars_per_s=cps,
        pitch_sd_st=pitch_sd_st,
        voiced=voiced,
        f0_med=f0_med,
    )


def prosody_gate(
    metrics: dict[str, Any],
    text: str,
    min_cps: float = DEFAULT_MIN_CPS,
    max_cps: float = DEFAULT_MAX_CPS,
    max_dead_pause_s: float = DEFAULT_MAX_DEAD_PAUSE_S,
    min_voiced: float = DEFAULT_MIN_VOICED,
    min_pitch_sd_st: float = DEFAULT_MIN_PITCH_SD_ST,
    multi_clause_chars: int = DEFAULT_MULTI_CLAUSE_CHARS,
    short_char_threshold: int = DEFAULT_SHORT_CHAR_THRESHOLD,
) -> tuple[bool, str | None]:
    """Check natural Alperen prosody & pause constraints. Returns (ok, reject_reason)."""
    if not metrics or metrics.get('dur_s', 0.0) <= 0.0:
        return False, 'silence'
    if metrics.get('voiced', 0.0) < min_voiced:
        return False, 'unvoiced'
    if metrics.get('max_pause_s', 0.0) > max_dead_pause_s:
        return False, 'dead_pause'

    n_chars = len(norm_text(text))
    cps = float(metrics.get('chars_per_s', 0.0))
    lo = DEFAULT_MIN_CPS_SHORT if n_chars < short_char_threshold else min_cps
    hi = DEFAULT_MAX_CPS_SHORT if n_chars < short_char_threshold else max_cps
    if cps < lo:
        return False, 'too_slow'
    if cps > hi:
        return False, 'too_fast'

    if metrics.get('pitch_sd_st', 0.0) < min_pitch_sd_st:
        return False, 'flat_pitch'

    if is_multi_clause(text, min_chars=multi_clause_chars) and int(metrics.get('pauses', 0)) < 1:
        return False, 'missing_pause'

    return True, None


# ---------------------------------------------------------------- Best-of-K Naturalness-First ranking
def naturalness_rank_score(
    *,
    timbre_z_score: float,
    wavlm_sim: float,
    prosody: dict[str, Any],
    text: str,
    utmos: float | None = None,
    target_cps: float = REAL_ALPEREN_CPS,
    target_pitch_sd_st: float = REAL_ALPEREN_PITCH_SD_ST,
) -> float:
    """Naturalness-First score for takes that ALREADY passed the hard intelligibility gate.

    INTENTIONALLY flat with respect to WER/CER (neither WER nor CER appears in this score!)
    so a natural 3–4% WER take with authentic timbre/pauses/pitch ALWAYS beats a robotic 0% WER take.
    Higher score is better.
    """
    exp_pauses = expected_pause_count(text)
    cps = float(prosody.get('chars_per_s', target_cps))
    pitch_sd = float(prosody.get('pitch_sd_st', target_pitch_sd_st))
    pauses = int(prosody.get('pauses', 0))

    score = (
        -1.50 * float(timbre_z_score)
        + 2.00 * float(wavlm_sim)
        - 0.35 * abs(cps - target_cps) / 2.0
        - 0.45 * abs(pitch_sd - target_pitch_sd_st) / 1.0
        - 0.60 * abs(pauses - exp_pauses)
    )
    if utmos is not None and math.isfinite(utmos):
        score += 0.50 * float(utmos)
    return float(score)


def evaluate_take(
    wav: np.ndarray,
    sr: int,
    text: str,
    asr_fn: Callable[[np.ndarray], dict[str, Any]],
    timbre_ref: tuple[np.ndarray, np.ndarray],
    voice: Any | None = None,
    utmos_fn: Callable[[np.ndarray], float] | None = None,
    *,
    max_wer: float = DEFAULT_MAX_WER,
    max_cer: float = DEFAULT_MAX_CER,
    max_start_cer: float = DEFAULT_MAX_START_CER,
    max_timbre_z: float = DEFAULT_MAX_TIMBRE_Z,
    min_cps: float = DEFAULT_MIN_CPS,
    max_cps: float = DEFAULT_MAX_CPS,
    max_dead_pause_s: float = DEFAULT_MAX_DEAD_PAUSE_S,
    min_voiced: float = DEFAULT_MIN_VOICED,
    min_pitch_sd_st: float = DEFAULT_MIN_PITCH_SD_ST,
    min_seconds: float = 0.35,
    max_seconds: float = 16.0,
    target_cps: float = REAL_ALPEREN_CPS,
    target_pitch_sd_st: float = REAL_ALPEREN_PITCH_SD_ST,
    use_pyin: bool = False,
) -> dict[str, Any]:
    """Run all hard gates and compute the Naturalness-First rank score for one synthesized take."""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim != 1 or len(x) == 0:
        return dict(ok=False, reason='silence')

    # Edge-trim leading/trailing silence (keeps 100 ms natural edge room, preserves internal pauses)
    x24 = resample(x, sr, SR)
    trimmed24 = trim(x24, pad=0.10)
    if trimmed24 is None or len(trimmed24) == 0:
        return dict(ok=False, reason='silence')

    # Apply the same edge crop at native sample rate so 48 kHz high-frequency content is preserved
    _, _, sp = core._speech_db(x24)
    runs = core._runs(sp)
    if not runs:
        return dict(ok=False, reason='silence')
    s_sec = max(0.0, runs[0][0] * 0.01 - 0.10)
    e_sec = min(len(x) / sr, runs[-1][1] * 0.01 + 0.10)
    x_trim = x[int(round(s_sec * sr)):int(round(e_sec * sr))]
    if len(x_trim) == 0:
        return dict(ok=False, reason='silence')

    # Check clipping before leveling
    if float((np.abs(x_trim) >= 0.999).mean()) > 0.001:
        return dict(ok=False, reason='clipping')

    x_lvl = level(x_trim)
    x24_lvl = resample(x_lvl, sr, SR)
    dur = len(x_lvl) / sr
    if not (min_seconds <= dur <= max_seconds):
        return dict(ok=False, reason='length', seconds=dur)

    # 1. Prosody & natural pause gate
    pros = measure_prosody(x24_lvl, SR, text, use_pyin=use_pyin)
    p_ok, p_reason = prosody_gate(
        pros,
        text,
        min_cps=min_cps,
        max_cps=max_cps,
        max_dead_pause_s=max_dead_pause_s,
        min_voiced=min_voiced,
        min_pitch_sd_st=min_pitch_sd_st,
    )
    if not p_ok:
        return dict(ok=False, reason=p_reason, prosody=pros, seconds=dur)

    # 2. 11-band spectral timbre_z gate (at native sr so all 11 bands are checked when sr >= 24k)
    tz = T.timbre_z(x_lvl, sr, timbre_ref)
    if tz['z_score'] > max_timbre_z:
        return dict(ok=False, reason='timbre_z', timbre=tz, prosody=pros, seconds=dur)

    # 3. WavLM speaker similarity gate (optional)
    sim_val = 1.0
    if voice is not None:
        sim_val = float(voice.sim(x24_lvl))
        if sim_val < voice.limit(x24_lvl):
            return dict(ok=False, reason='voice_sim', sim=sim_val, timbre=tz, prosody=pros, seconds=dur)

    # 4. ASR + clip-start phantom-syllable gate + hard WER/CER band
    asr_out = asr_fn(x24_lvl)
    hyp = asr_out['text'] if isinstance(asr_out, dict) else str(asr_out)
    start_info = clip_start_metrics(text, hyp, max_start_cer=max_start_cer)
    if not start_info['ok']:
        return dict(
            ok=False,
            reason=start_info['reason'] or 'clip_start',
            hyp=hyp,
            start=start_info,
            timbre=tz,
            sim=sim_val,
            prosody=pros,
            seconds=dur,
        )

    w_err = wer(text, hyp)
    c_err = cer(text, hyp)
    if w_err > max_wer or c_err > max_cer:
        return dict(
            ok=False,
            reason='words',
            hyp=hyp,
            wer=w_err,
            cer=c_err,
            start=start_info,
            timbre=tz,
            sim=sim_val,
            prosody=pros,
            seconds=dur,
        )

    # 5. Optional UTMOS & Naturalness-First ranking score (flat inside passing WER/CER band!)
    utmos_val = float(utmos_fn(x24_lvl)) if utmos_fn is not None else None
    rank = naturalness_rank_score(
        timbre_z_score=tz['z_score'],
        wavlm_sim=sim_val,
        prosody=pros,
        text=text,
        utmos=utmos_val,
        target_cps=target_cps,
        target_pitch_sd_st=target_pitch_sd_st,
    )
    return dict(
        ok=True,
        reason=None,
        wav=x_lvl,
        sr=sr,
        seconds=dur,
        hyp=hyp,
        wer=w_err,
        cer=c_err,
        start=start_info,
        timbre=tz,
        sim=sim_val,
        prosody=pros,
        utmos=utmos_val,
        rank_score=rank,
    )


def select_best_of_k(candidates: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the passing candidate with the highest Naturalness-First `rank_score`."""
    passing = [c for c in candidates if c.get('ok')]
    if not passing:
        return None
    return max(passing, key=lambda c: float(c['rank_score']))


# ---------------------------------------------------------------- LeakCheck (Freya + Antalia-eval + me_read/val)
def antalia_eval_sentences(local_files_only: bool = False) -> list[str]:
    """Load the held-out Turkish eval prompts of `cloud0day3/antalia-eval` (skipping large Common Voice manifests)."""
    from huggingface_hub import HfApi, hf_hub_download

    repo = 'cloud0day3/antalia-eval'
    files = sorted(HfApi().list_repo_files(repo, repo_type='dataset'))
    texts: list[str] = []
    for f in files:
        fl = f.lower()
        if 'manifests/' in fl or 'dataset_infos' in fl:
            continue
        if fl.endswith('.jsonl'):
            p = hf_hub_download(repo, f, repo_type='dataset', local_files_only=local_files_only)
            for line in open(p, encoding='utf-8'):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if isinstance(r, str):
                    texts.append(r)
                elif isinstance(r, dict):
                    t = r.get('text') or r.get('text_spoken') or r.get('prompt') or r.get('sentence')
                    if t:
                        texts.append(str(t))
    return texts


def build_leak_check(
    val_texts: Sequence[str] = (),
    freya_texts: Sequence[str] | None = None,
    antalia_texts: Sequence[str] | None = None,
    include_held_out: bool = True,
) -> LeakCheck:
    """Build strict LeakCheck covering Freya-TR-Eval, Antalia-eval, and `me_read/val`."""
    all_texts: list[str] = list(val_texts)
    if include_held_out:
        all_texts.extend(HELD_OUT_ME_VAL)
    all_texts.extend(freya_sentences() if freya_texts is None else freya_texts)
    all_texts.extend(antalia_eval_sentences() if antalia_texts is None else antalia_texts)
    return LeakCheck(all_texts)


# ---------------------------------------------------------------- conversational prompt selector
STRATA_WEIGHTS = {
    'multi_clause': 0.30,
    'question': 0.15,
    'exclamation': 0.10,
    'dialogue': 0.20,
    'numbers_dates': 0.15,
    'short_utterance': 0.10,
}

_DIALOGUE_RE = re.compile(
    r'(?:^|\s)(?:ya|yani|bak|neyse|tamam|tabii|aynen|vallahi|gerçekten|hadi|efendim|merhaba|selam|bence|aslında|şimdi)\b|[—–“”"]',
    re.IGNORECASE,
)
_NUMBER_WORD_RE = re.compile(
    r'\d|\b(?:bir|iki|üç|dört|beş|altı|yedi|sekiz|dokuz|on|yirmi|otuz|kırk|elli|altmış|yetmiş|seksen|doksan|yüz|bin|milyon|yüzde|lira|ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık|saat)\b',
    re.IGNORECASE,
)


def classify_prompt_stratum(text: str) -> str:
    """Assign a Turkish prompt to one of the 6 conversational strata."""
    t = text.strip()
    words = plain(t).split()
    if 1 <= len(words) <= 3 and len(t) <= 28:
        return 'short_utterance'
    if '?' in t:
        return 'question'
    if '!' in t:
        return 'exclamation'
    if _NUMBER_WORD_RE.search(t) and (re.search(r'\d', t) or len(_NUMBER_WORD_RE.findall(t)) >= 2):
        return 'numbers_dates'
    if is_multi_clause(t):
        return 'multi_clause'
    if _DIALOGUE_RE.search(t):
        return 'dialogue'
    if CLAUSE_PUNCT_RE.search(t):
        return 'multi_clause'
    return 'dialogue'


def _capitalize_tr(t: str) -> str:
    if not t:
        return t
    first = 'İ' if t[0] == 'i' else ('I' if t[0] == 'ı' else t[0].upper())
    return first + t[1:]


def alania_domain_texts(max_rows: int = 100_000) -> Iterable[dict[str, Any]]:
    """Stream Turkish prompts from `cloud0day3/alania-domain-text-tr`."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    repo = 'cloud0day3/alania-domain-text-tr'
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type='dataset') if f.endswith('.parquet'))
    seen = 0
    for f in files:
        local_p = hf_hub_download(repo, f, repo_type='dataset')
        pf = pq.ParquetFile(local_p)
        cols = pf.schema_arrow.names
        tcol = next((c for c in ('text_model', 'text_raw', 'text_spoken', 'text', 'sentence', 'prompt') if c in cols), None)
        if not tcol:
            continue
        idcol = next((c for c in ('line_id', 'id', 'uid', 'row_id') if c in cols), None)
        catcol = next((c for c in ('domain', 'category', 'text_category', 'cat') if c in cols), None)
        read_cols = [c for c in (idcol, tcol, catcol) if c]
        for batch in pf.iter_batches(2048, columns=read_cols):
            for idx, r in enumerate(batch.to_pylist()):
                yield dict(
                    id=str(r[idcol]) if idcol else f'{f}:{seen + idx}',
                    text=r[tcol],
                    cat=r.get(catcol) if catcol else None,
                )
                seen += 1
                if max_rows and seen >= max_rows:
                    return


def pick_conversational_prompts(
    rows: Iterable[dict[str, Any]],
    n: int,
    leak: LeakCheck,
    weights: dict[str, float] | None = None,
    max_chars: int = 200,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Select `n` leak-free prompts stratified across the 6 conversational strata.

    Preserves 1–3 word short utterances alongside multi-clause, question, exclamation,
    dialogue, and numbers/dates prompts. Prioritizes phonetic trigram diversity within each stratum.
    """
    wmap = dict(STRATA_WEIGHTS if weights is None else weights)
    seen: set[str] = set()
    buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

    for idx, r in enumerate(rows):
        raw_t = re.sub(r'^[\s\-–—•]+', '', str(r.get('text') or '')).strip()
        if not raw_t:
            continue
        stratum = r.get('stratum') or classify_prompt_stratum(raw_t)
        t, why = spoken_text(raw_t)
        if why:
            continue
        k = plain(t)
        if not k or len(k) > max_chars or k in seen or leak.hit(t):
            continue
        if stratum != 'short_utterance' and len(k) < 12:
            continue
        seen.add(k)
        buckets[stratum].append(
            dict(
                id=str(r.get('id', f'p_{idx:06d}')),
                text=_capitalize_tr(t),
                cat=stratum,
                src_cat=r.get('cat') or stratum,
                k=f' {k} ',
            )
        )

    rng = np.random.default_rng(seed)
    all_items = [it for items in buckets.values() for it in items]
    if not all_items:
        return []
    trigrams = collections.Counter(it['k'][i:i + 3] for it in all_items for i in range(max(0, len(it['k']) - 2)))
    for stratum, items in buckets.items():
        rng.shuffle(items)
        for it in items:
            g = {it['k'][i:i + 3] for i in range(max(0, len(it['k']) - 2))}
            it['rare'] = sum(trigrams[x] ** -0.5 for x in g) / max(1, len(g))
        items.sort(key=lambda x: -x['rare'])
        if stratum != 'short_utterance' and len(items) >= 20:
            buckets[stratum] = items[len(items) // 10:]

    total_w = sum(wmap.values()) or 1.0
    quotas = {s: max(1, int(round(n * (w / total_w)))) for s, w in wmap.items()}

    out: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    iters = {s: iter(buckets.get(s, [])) for s in wmap}

    rem = dict(quotas)
    while len(out) < n and any(v > 0 for v in rem.values()):
        progressed = False
        for s in wmap:
            if rem[s] <= 0 or len(out) >= n:
                continue
            it = next(iters[s], None)
            if it is None:
                rem[s] = 0
                continue
            rem[s] -= 1
            if it['id'] not in used_ids:
                used_ids.add(it['id'])
                out.append(dict(id=it['id'], text=it['text'], cat=it['cat']))
                progressed = True
        if not progressed:
            break

    if len(out) < n:
        leftover = [iter(buckets.get(s, [])) for s in buckets]
        while len(out) < n and leftover:
            for q in list(leftover):
                it = next(q, None)
                if it is None:
                    leftover.remove(q)
                    continue
                if it['id'] not in used_ids:
                    used_ids.add(it['id'])
                    out.append(dict(id=it['id'], text=it['text'], cat=it['cat']))
                    if len(out) >= n:
                        break
    return out[:n]


# ---------------------------------------------------------------- real-voice loader (native sr preserved!)
def load_me_raw(path: str, mimi: Any = None) -> tuple[list[tuple[str, str, np.ndarray, int]], list[str]]:
    """Load Alperen recordings preserving native sample rate -> ([(id, text, wav, sr)], val_texts).

    Supports:
      - Raw folder with `metadata.jsonl` + optional `sentences.json` + `<id>.wav` (or `audio` field)
      - Legacy `tokens/me_read` (`train_read.npz` + `val.npz`, requires `mimi` decoder)
    """
    meta_path = os.path.join(path, 'metadata.jsonl')
    if os.path.exists(meta_path):
        rows = [json.loads(l) for l in open(meta_path, encoding='utf-8') if l.strip()]
        sent_path = os.path.join(path, 'sentences.json')
        src = {s['id']: s for s in json.load(open(sent_path, encoding='utf-8'))} if os.path.exists(sent_path) else {}
        out: list[tuple[str, str, np.ndarray, int]] = []
        for r in rows:
            rid = str(r.get('id') or r.get('key'))
            wav_path = r.get('audio') or os.path.join(path, f'{rid}.wav')
            if not os.path.exists(wav_path):
                continue
            wav, sr = sf.read(wav_path, dtype='float32', always_2d=True)
            wav = wav.mean(1)
            # Strip 0.15 s key-click only when sentences.json (me_read recorder) is present
            if src and len(wav) > int(0.30 * sr):
                wav = wav[int(0.15 * sr):]
            text = r.get('text') or (src[rid]['text'] if rid in src else '')
            if not text:
                continue
            w24 = resample(wav, sr, SR)
            runs = core._runs(core._speech_db(w24)[2])
            if not runs:
                continue
            s_sec = max(0.0, runs[0][0] * 0.01 - 0.10)
            e_sec = min(len(wav) / sr, runs[-1][1] * 0.01 + 0.10)
            seg = wav[int(round(s_sec * sr)):int(round(e_sec * sr))]
            if len(seg) > 0:
                out.append((rid, text, level(seg), int(sr)))
        if src:
            non_own = [c for c in out if src.get(c[0], {}).get('src') != 'own']
            val_ids = {c[0] for c in non_own[10::20]}
            return [c for c in out if c[0] not in val_ids], [src[i]['text'] for i in val_ids]
        return out, []

    if mimi is None:
        raise ValueError(f'{path}: no metadata.jsonl found; pass a Mimi decoder to read train_read.npz')
    clips = core.read_shard(os.path.join(path, 'train_read.npz'))
    val = [t for _, t, _ in core.read_shard(os.path.join(path, 'val.npz'))]
    return [(f'read_{i:04d}', t, mimi.decode(c), SR) for i, (_, t, c) in enumerate(clips)], val


def build_references(
    clips: Sequence[tuple[str, str, np.ndarray, int]],
    voice: Any | None,
    folder: str,
    n: int = 6,
    seconds: float = 20.0,
) -> list[str]:
    """Create `n` clean ~20 s reference WAVs (native max sr) from Alperen's real recordings."""
    os.makedirs(folder, exist_ok=True)
    if voice is not None and hasattr(voice, 'real') and len(voice.real) == len(clips):
        order = [clips[i] for i in np.argsort(-voice.real) if len(clips[i][2]) / clips[i][3] > 2.0]
    else:
        order = [c for c in clips if len(c[2]) / c[3] > 2.0]
    if not order:
        order = list(clips)
    ref_sr = max(c[3] for c in order)
    refs: list[list[np.ndarray]] = [[] for _ in range(n)]
    dur = [0.0] * n
    gap = np.zeros(int(0.3 * ref_sr), dtype=np.float32)
    for _, _, x, sr in order:
        k = int(np.argmin(dur))
        if dur[k] >= seconds:
            break
        xr = resample(x, sr, ref_sr)
        refs[k].extend([xr, gap])
        dur[k] += len(xr) / ref_sr + 0.3
    paths: list[str] = []
    for k, parts in enumerate(refs):
        if not parts:
            continue
        p = os.path.join(folder, f'ref_{k}.wav')
        sf.write(p, np.concatenate(parts[:-1]), ref_sr)
        paths.append(p)
    return paths


# ---------------------------------------------------------------- DistillV2Writer (48k/24k WAV + metadata + optional AudioVAE2 cache)
class DistillV2Writer:
    """Resumable writer for Distillation v2: WAVs (48kHz or 24kHz) + metadata.jsonl + optional AudioVAE2 cache."""

    def __init__(
        self,
        out: str,
        out_sr: int = 48000,
        vae: Any = None,
        shard_clips: int = 500,
        vae_batch: int = 16,
        listen: int = 20,
        speaker_tag: int = ME,
    ):
        os.makedirs(out, exist_ok=True)
        os.makedirs(os.path.join(out, 'listen'), exist_ok=True)
        self.out = out
        self.out_sr = int(out_sr)
        self.vae = vae
        self.shard_clips = shard_clips
        self.vae_batch = vae_batch
        self.listen = listen
        self.speaker_tag = int(speaker_tag)

        self.meta_path = os.path.join(out, 'metadata.jsonl')
        self.rej_path = os.path.join(out, 'rejected.jsonl')
        self.vae_dir = os.path.join(out, 'audiovae2')

        self.done: set[str] = set()
        self.clips = 0
        self.seconds = 0.0
        self.reasons: collections.Counter[str] = collections.Counter()
        self._vae_wait: list[tuple[np.ndarray, int, list[int], int]] = []
        self._vae_buf: list[tuple[np.ndarray, np.ndarray, int]] = []
        self._vae_shard = 0

        for m in self._lines(self.meta_path):
            k = str(m.get('key') or m.get('id'))
            self.done.add(k)
            self.clips += 1
            self.seconds += float(m.get('seconds', 0.0))
        for m in self._lines(self.rej_path):
            self.done.add(str(m['key']))
            self.reasons[m['reason']] += 1
        if self.vae is not None:
            os.makedirs(self.vae_dir, exist_ok=True)
            existing = sorted(glob.glob(os.path.join(self.vae_dir, 'distill_v2_*.npz')))
            for p in existing:
                m = re.search(r'distill_v2_(\d+)\.npz$', p)
                if m:
                    self._vae_shard = max(self._vae_shard, int(m.group(1)) + 1)

    @staticmethod
    def _lines(path: str) -> Iterable[dict[str, Any]]:
        if not os.path.exists(path):
            return
        with open(path, encoding='utf-8') as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    pass

    def add(self, key: str, wav: np.ndarray, sr: int, text: str, **meta: Any) -> str:
        x = resample(np.asarray(wav, dtype=np.float32), sr, self.out_sr)
        wav_path = os.path.join(self.out, f'{key}.wav')
        sf.write(wav_path, x, self.out_sr)
        sec = round(len(x) / self.out_sr, 3)

        listen_wavs = glob.glob(os.path.join(self.out, 'listen', '*.wav'))
        if len(listen_wavs) < self.listen:
            sf.write(os.path.join(self.out, 'listen', f'{len(listen_wavs):02d}.wav'), x, self.out_sr)

        row = dict(
            id=key,
            key=key,
            audio=os.path.abspath(wav_path),
            text=text,
            speaker=self.speaker_tag,
            sr=self.out_sr,
            seconds=sec,
            **meta,
        )
        with open(self.meta_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

        self.done.add(key)
        self.clips += 1
        self.seconds += sec

        if self.vae is not None:
            ids = encode_text(text)
            if ids:
                self._vae_wait.append((x, self.out_sr, ids, self.speaker_tag))
                if len(self._vae_wait) >= self.vae_batch:
                    self._encode_vae()
                if len(self._vae_buf) >= self.shard_clips:
                    self._flush_vae_shard()
        return wav_path

    def reject(self, key: str, reason: str, **meta: Any) -> None:
        self.done.add(key)
        self.reasons[reason] += 1
        with open(self.rej_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(dict(key=key, reason=reason, **meta), ensure_ascii=False) + '\n')

    def _encode_vae(self) -> None:
        if not self._vae_wait:
            return
        wavs = [w for w, _, _, _ in self._vae_wait]
        sr0 = self._vae_wait[0][1]
        latents = self.vae.encode_batch(wavs, sr=sr0)
        for z, (_, _, ids, spk) in zip(latents, self._vae_wait):
            arr = z.detach().cpu().numpy() if hasattr(z, 'detach') else np.asarray(z)
            self._vae_buf.append((arr.astype(np.float16), np.asarray(ids, dtype=np.int16), int(spk)))
        self._vae_wait = []

    def _flush_vae_shard(self) -> None:
        self._encode_vae()
        if not self._vae_buf:
            return
        os.makedirs(self.vae_dir, exist_ok=True)
        path = os.path.join(self.vae_dir, f'distill_v2_{self._vae_shard:04d}.npz')
        tmp = path[:-4] + '.part.npz'
        np.savez(
            tmp,
            feat=np.concatenate([b[0] for b in self._vae_buf]),
            lens=np.array([len(b[0]) for b in self._vae_buf], dtype=np.int32),
            text=np.concatenate([b[1] for b in self._vae_buf]).astype(np.int16),
            text_lens=np.array([len(b[1]) for b in self._vae_buf], dtype=np.int32),
            speaker=np.array([b[2] for b in self._vae_buf], dtype=np.int8),
        )
        os.replace(tmp, path)
        self._vae_shard += 1
        self._vae_buf = []

    def flush(self) -> None:
        if self.vae is not None:
            self._flush_vae_shard()
            open(os.path.join(self.vae_dir, 'distill_v2.complete'), 'w').close()

    def summary(self) -> str:
        n = self.clips + sum(self.reasons.values())
        return f'{self.clips} clips, {self.seconds / 3600:.2f} h kept ({self.clips / max(1, n):.0%}) | rejected: {dict(self.reasons.most_common())}'


def untried_v2(items: Sequence[dict[str, Any]], folder: str) -> list[dict[str, Any]]:
    """Filter out items already kept or rejected in an earlier v2 (or v1) distillation folder."""
    keys: set[str] = set()
    for p in [os.path.join(folder, 'metadata.jsonl'), os.path.join(folder, 'rejected.jsonl')] + glob.glob(os.path.join(folder, 'train_*.jsonl')):
        for m in DistillV2Writer._lines(p):
            k = m.get('key') or m.get('id')
            if k is not None:
                keys.add(str(k))
    return [it for it in items if str(it['id']) not in keys]


# ---------------------------------------------------------------- main Best-of-K distillation loop
def distill_v2(
    items: Sequence[dict[str, Any]],
    teacher: Any,
    refs: Sequence[str],
    timbre_ref: tuple[np.ndarray, np.ndarray],
    asr: Callable[[np.ndarray], dict[str, Any]],
    writer: DistillV2Writer,
    voice: Any | None = None,
    utmos: Callable[[np.ndarray], float] | None = None,
    *,
    k: int = 3,
    max_wer: float = DEFAULT_MAX_WER,
    max_cer: float = DEFAULT_MAX_CER,
    max_start_cer: float = DEFAULT_MAX_START_CER,
    max_timbre_z: float = DEFAULT_MAX_TIMBRE_Z,
    min_cps: float = DEFAULT_MIN_CPS,
    max_cps: float = DEFAULT_MAX_CPS,
    max_dead_pause_s: float = DEFAULT_MAX_DEAD_PAUSE_S,
    min_voiced: float = DEFAULT_MIN_VOICED,
    min_pitch_sd_st: float = DEFAULT_MIN_PITCH_SD_ST,
    use_pyin: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run Best-of-K Naturalness-First voice distillation without WSOLA."""
    t0 = time.time()
    made_s = 0.0
    stats: dict[str, list[float]] = collections.defaultdict(list)

    for idx, it in enumerate(items):
        key = str(it['id'])
        if key in writer.done:
            continue

        candidates: list[dict[str, Any]] = []
        fails: list[str] = []
        for take_idx in range(k):
            seed = zlib.crc32(f'{key}|v2|{take_idx}'.encode('utf-8'))
            ref = refs[seed % len(refs)]
            y, sr = teacher.speak(it['text'], ref, seed)
            made_s += len(y) / max(1, sr)
            ev = evaluate_take(
                y,
                sr,
                it['text'],
                asr_fn=asr,
                timbre_ref=timbre_ref,
                voice=voice,
                utmos_fn=utmos,
                max_wer=max_wer,
                max_cer=max_cer,
                max_start_cer=max_start_cer,
                max_timbre_z=max_timbre_z,
                min_cps=min_cps,
                max_cps=max_cps,
                max_dead_pause_s=max_dead_pause_s,
                min_voiced=min_voiced,
                min_pitch_sd_st=min_pitch_sd_st,
                use_pyin=use_pyin,
            )
            ev['take_idx'] = take_idx
            ev['ref'] = os.path.basename(ref)
            candidates.append(ev)
            if not ev['ok']:
                fails.append(str(ev['reason']))

        winner = select_best_of_k(candidates)
        if winner is not None:
            p = winner['prosody']
            tz = winner['timbre']
            n_passed = sum(1 for c in candidates if c.get('ok'))
            writer.add(
                key,
                winner['wav'],
                winner['sr'],
                it['text'],
                cat=it.get('cat', 'other'),
                wer=round(winner['wer'], 4),
                cer=round(winner['cer'], 4),
                start_cer=round(winner['start']['start_cer'], 4),
                sim=round(winner['sim'], 4),
                timbre_z=round(tz['z_score'], 4),
                timbre_band=tz['max_err_band'],
                timbre_db=round(tz['max_err_db'], 2),
                pauses=int(p['pauses']),
                pause_s=round(p['pause_s'], 3),
                max_pause_s=round(p['max_pause_s'], 3),
                chars_per_s=round(p['chars_per_s'], 2),
                pitch_sd_st=round(p['pitch_sd_st'], 3),
                voiced=round(p['voiced'], 3),
                utmos=round(winner['utmos'], 3) if winner.get('utmos') is not None else None,
                rank_score=round(winner['rank_score'], 4),
                ref=winner['ref'],
                k_tried=k,
                k_passed=n_passed,
                picked_k=int(winner['take_idx']),
            )
            stats['wer'].append(winner['wer'])
            stats['cer'].append(winner['cer'])
            stats['timbre_z'].append(tz['z_score'])
            stats['sim'].append(winner['sim'])
            stats['cps'].append(p['chars_per_s'])
            stats['pauses'].append(p['pauses'])
        else:
            primary_reason = collections.Counter(fails).most_common(1)[0][0] if fails else 'unknown'
            writer.reject(key, primary_reason, text=it['text'], cat=it.get('cat', 'other'), fails=fails)

        if (idx + 1) % 50 == 0:
            el = time.time() - t0
            log(f'{idx + 1}/{len(items)} | {writer.summary()} | {el / 60:.1f} min, {el / max(made_s, 1e-6):.2f}x compute')

    writer.flush()
    report = dict(
        kept=writer.clips,
        hours=round(writer.seconds / 3600, 4),
        rejected=dict(writer.reasons),
        k=k,
        out_sr=writer.out_sr,
        mean_wer=float(np.mean(stats['wer'])) if stats['wer'] else None,
        mean_cer=float(np.mean(stats['cer'])) if stats['cer'] else None,
        median_timbre_z=float(np.median(stats['timbre_z'])) if stats['timbre_z'] else None,
        median_sim=float(np.median(stats['sim'])) if stats['sim'] else None,
        mean_cps=float(np.mean(stats['cps'])) if stats['cps'] else None,
        mean_pauses=float(np.mean(stats['pauses'])) if stats['pauses'] else None,
        minutes=round((time.time() - t0) / 60, 2),
    )
    with open(os.path.join(writer.out, 'report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    log(json.dumps(report, ensure_ascii=False))
    return report


# ---------------------------------------------------------------- VoxCPM2 rank-32 LoRA prep helper
def calibrate_lora_steps(total_minutes: float, override: int | None = None) -> int:
    """Calibrate VoxCPM2 rank-32 LoRA steps within [200, 400] based on real speech minutes."""
    if override is not None:
        return int(max(200, min(400, override)))
    if total_minutes <= 5.0:
        return 200
    if total_minutes <= 20.0:
        return 300
    return 400


def prep_lora_v2(
    clips: Sequence[tuple[str, str, np.ndarray, int]],
    folder: str,
    base_model_dir: str,
    *,
    lora_steps: int | None = None,
    out_sr: int = 48000,
    rank: int = 32,
    alpha: int = 32,
) -> dict[str, Any]:
    """Prepare calibrated rank-32 VoxCPM2 LoRA training files (48 kHz out, 200–400 steps) + Colab script."""
    os.makedirs(os.path.join(folder, 'wav'), exist_ok=True)
    total_sec = 0.0
    manifest = os.path.join(folder, 'train.jsonl')
    with open(manifest, 'w', encoding='utf-8') as f:
        for cid, text, wav, sr in clips:
            x = resample(wav, sr, out_sr) if sr != out_sr else np.asarray(wav, dtype=np.float32)
            p = os.path.abspath(os.path.join(folder, 'wav', f'{cid}.wav'))
            sf.write(p, x, out_sr)
            total_sec += len(x) / out_sr
            f.write(json.dumps(dict(audio=p, text=text), ensure_ascii=False) + '\n')

    total_min = total_sec / 60.0
    steps = calibrate_lora_steps(total_min, override=lora_steps)
    warmup = max(20, steps // 10)
    save_interval = max(100, steps // 2)
    abs_dir = os.path.abspath(folder)
    yaml_path = os.path.join(folder, 'lora.yaml')

    yaml_text = f"""# VoxCPM2 rank-{rank} LoRA for Alperen ({len(clips)} clips, {total_min:.1f} min)
# Recommended GPU: Colab L4 (24 GB, 2.73 units/hr; ~3-5 min total). Do NOT waste A100-80GB here.
pretrained_path: {base_model_dir}
train_manifest: {abs_dir}/train.jsonl
val_manifest: null
sample_rate: 16000
out_sample_rate: {out_sr}
batch_size: 2
grad_accum_steps: 8
num_workers: 2
preprocessing_num_workers: 2
num_iters: {steps}
max_steps: {steps}
log_interval: 10
valid_interval: {steps}
save_interval: {save_interval}
learning_rate: 0.0001
weight_decay: 0.01
warmup_steps: {warmup}
max_batch_tokens: 8192
max_grad_norm: 1.0
save_path: {abs_dir}/ckpt
tensorboard: {abs_dir}/logs
lambdas: {{loss/diff: 1.0, loss/stop: 1.0}}
lora: {{enable_lm: true, enable_dit: true, enable_proj: false, r: {rank}, alpha: {alpha}, dropout: 0.0}}
"""
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_text)

    colab_cmd = (
        f"python scripts/train_voxcpm_finetune.py --config_path {abs_dir}/lora.yaml"
    )
    sh_path = os.path.join(folder, 'run_lora_colab.sh')
    sh_text = f"""#!/usr/bin/env bash
# Turnkey Colab L4 runner for Alperen VoxCPM2 rank-{rank} LoRA ({steps} steps, 48 kHz out)
set -uo pipefail
VOXCPM_REPO="${{VOXCPM_REPO:-/content/VoxCPM}}"
if [ ! -d "$VOXCPM_REPO" ]; then
  git clone --depth 1 https://github.com/OpenBMB/VoxCPM.git "$VOXCPM_REPO"
fi
cd "$VOXCPM_REPO"
{colab_cmd}
if [ "${{AUTO_UNASSIGN:-0}}" = "1" ]; then
  python3 -c "from google.colab import runtime; runtime.unassign()" || true
fi
"""
    with open(sh_path, 'w', encoding='utf-8') as f:
        f.write(sh_text)
    os.chmod(sh_path, 0o755)

    info = dict(
        clips=len(clips),
        minutes=round(total_min, 2),
        steps=steps,
        rank=rank,
        alpha=alpha,
        out_sr=out_sr,
        yaml=yaml_path,
        manifest=manifest,
        script=sh_path,
        colab_cmd=colab_cmd,
    )
    print(f"[prep_lora_v2] {len(clips)} clips ({total_min:.1f} min) -> {yaml_path} ({steps} steps, r={rank}, {out_sr} Hz)")
    print(f"[prep_lora_v2] Colab L4 command: {colab_cmd}")
    return info


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description='Alperen Voice Distillation v2 (Naturalness-First, AudioVAE2-ready)')
    ap.add_argument('--me', required=True, help='Real Alperen recordings folder (metadata.jsonl + *.wav or tokens/me_read)')
    ap.add_argument('--conv_me', default=None, help='Optional second folder of conversational Alperen recordings')
    ap.add_argument('--out', required=True, help='Output directory for 48k/24k WAVs, metadata.jsonl, and optional AudioVAE2 cache')
    ap.add_argument('--n', type=int, default=500, help='Number of stratified conversational prompts to synthesize')
    ap.add_argument('--k', type=int, default=3, help='Best-of-K takes per prompt (Naturalness-First selection)')
    ap.add_argument('--teacher', choices=['voxcpm2', 'xtts'], default='voxcpm2')
    ap.add_argument('--lora', default=None, help='Path to trained VoxCPM2 rank-32 LoRA checkpoint folder')
    ap.add_argument('--texts', default=None, help='Optional local json/jsonl prompt pool (default: alania-domain-text-tr)')
    ap.add_argument('--out_sr', type=int, choices=[24000, 48000], default=48000, help='Output WAV sample rate')
    ap.add_argument('--max_wer', type=float, default=DEFAULT_MAX_WER)
    ap.add_argument('--max_cer', type=float, default=DEFAULT_MAX_CER)
    ap.add_argument('--max_start_cer', type=float, default=DEFAULT_MAX_START_CER)
    ap.add_argument('--max_timbre_z', type=float, default=DEFAULT_MAX_TIMBRE_Z)
    ap.add_argument('--min_cps', type=float, default=DEFAULT_MIN_CPS)
    ap.add_argument('--max_cps', type=float, default=DEFAULT_MAX_CPS)
    ap.add_argument('--whisper', default='large-v3-turbo')
    ap.add_argument('--utmos', action='store_true', help='Include UTMOS in Naturalness-First ranking')
    ap.add_argument('--cache_audiovae2', action='store_true', help='Also write AudioVAE2 (25Hz x 64) latent .npz shards')
    ap.add_argument('--after', metavar='DIR', default=None, help='Skip prompt IDs already tried in DIR')
    ap.add_argument('--prep_lora', metavar='VOXCPM2_DIR', default=None, help='Only write rank-32 VoxCPM2 LoRA files and exit')
    ap.add_argument('--lora_steps', type=int, default=None, help='Override auto-calibrated LoRA steps (200-400)')
    ap.add_argument('--seed', type=int, default=0)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    from pipeline import distill as legacy_distill

    mimi = None
    if not os.path.exists(os.path.join(a.me, 'metadata.jsonl')):
        mimi = core.Mimi()
    clips, val = load_me_raw(a.me, mimi=mimi)
    if a.conv_me:
        conv_clips, conv_val = load_me_raw(a.conv_me)
        clips.extend((f'conv_{cid}', txt, wav, sr) for cid, txt, wav, sr in conv_clips)
        val.extend(conv_val)
    total_min = sum(len(x) / sr for _, _, x, sr in clips) / 60.0
    print(f'[distill_v2] {len(clips)} real Alperen clips ({total_min:.1f} min), {len(val)} val texts held out')

    if a.prep_lora:
        prep_lora_v2(clips, a.out, a.prep_lora, lora_steps=a.lora_steps, out_sr=a.out_sr)
        return 0

    leak = build_leak_check(val_texts=val)
    if a.texts:
        raw = open(a.texts, encoding='utf-8').read()
        rows = json.loads(raw) if raw.lstrip().startswith('[') else [json.loads(l) for l in raw.splitlines() if l.strip()]
    else:
        rows = alania_domain_texts()

    items = pick_conversational_prompts(rows, a.n, leak, seed=a.seed)
    if a.after:
        items = untried_v2(items, a.after)
    print(f'[distill_v2] {len(items)} stratified prompts ready | sample: {[it["text"] for it in items[:3]]}')

    # Fit 11-band spectral timbre profile + WavLM speaker reference from real Alperen clips
    timbre_ref = T.fit_speaker_profile([(wav, sr) for _, _, wav, sr in clips])
    clips_24k = [(cid, txt, resample(wav, sr, SR)) for cid, txt, wav, sr in clips]
    voice = legacy_distill.Voice(clips_24k, core.Speaker())
    utmos_fn = core.Utmos() if a.utmos else None

    # Keep AudioVAE2 unloaded during VoxCPM2+Whisper distillation to stay within 12.7 GB T4 host RAM;
    # encode all kept WAVs to AudioVAE2 in a clean second pass after freeing teacher & Whisper.
    writer = DistillV2Writer(a.out, out_sr=a.out_sr, vae=None)
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(clips, voice, tmp)
        teacher = legacy_distill.VoxCPM2(a.lora) if a.teacher == 'voxcpm2' else legacy_distill.XTTS()
        asr = core.Whisper(a.whisper)
        distill_v2(
            items,
            teacher,
            refs,
            timbre_ref,
            asr,
            writer,
            voice=voice,
            utmos=utmos_fn,
            k=a.k,
            max_wer=a.max_wer,
            max_cer=a.max_cer,
            max_start_cer=a.max_start_cer,
            max_timbre_z=a.max_timbre_z,
            min_cps=a.min_cps,
            max_cps=a.max_cps,
        )
        del teacher, asr, voice, utmos_fn
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if a.cache_audiovae2:
        from exp.audiovae2 import AudioVAE2
        import soundfile as sf
        vae = AudioVAE2.from_pretrained(core.device())
        vae_dir = os.path.join(a.out, 'audiovae2')
        os.makedirs(vae_dir, exist_ok=True)
        meta_path = os.path.join(a.out, 'metadata.jsonl')
        rows_kept = DistillV2Writer._lines(meta_path)
        wavs_24k, text_ids, spks = [], [], []
        for r in rows_kept:
            wp = os.path.join(a.out, r.get('file') or f"wav/{r['key']}.wav")
            if not os.path.exists(wp):
                continue
            ids = encode_text(r['text'])
            if not ids:
                continue
            y, sr = sf.read(wp, dtype='float32')
            if y.ndim > 1:
                y = y.mean(1)
            wavs_24k.append(resample(y, sr, SR))
            text_ids.append(np.array(ids, dtype=np.int16))
            spks.append(int(r.get('speaker', ME)))
        feats = []
        for i in range(0, len(wavs_24k), 16):
            feats.extend([z.cpu().numpy().astype(np.float16) for z in vae.encode_batch(wavs_24k[i:i + 16], SR)])
        if feats:
            out_p = os.path.join(vae_dir, 'distill_v2_0000.npz')
            tmp_p = out_p[:-4] + '.part.npz'
            np.savez(
                tmp_p,
                feat=np.concatenate(feats),
                lens=np.array([len(f) for f in feats], dtype=np.int32),
                text=np.concatenate(text_ids).astype(np.int16),
                text_lens=np.array([len(t) for t in text_ids], dtype=np.int32),
                speaker=np.array(spks, dtype=np.int8),
            )
            os.replace(tmp_p, out_p)
            open(os.path.join(vae_dir, 'distill_v2.complete'), 'w').write(json.dumps(dict(clips=len(feats))))
            print(f'[distill_v2] cached {len(feats)} AudioVAE2 clips -> {out_p}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
