"""Naturalness-first composite reward, hard pathology gate, preference pair builder,
and Bradley-Terry human preference calibration for v4 Turkish TTS post-training.

Core design principle (Freya / Tunga insight):
  Natural conversational Turkish speech sits around ~4-5% Whisper WER, NOT 0-1% WER.
  Optimizing WER down toward 0% produces stiff, over-articulated, robotic speech with
  collapsed pausing. Therefore:
    1. Intelligibility (WER/CER) + acoustic pathologies are enforced ONLY as a hard
       pass/fail gate (e.g. WER <= 6.0%, CER <= 3.5%, clean clip start, no runaway
       duration, no dead pause > 1.0s, voiced & F0 inside speaker band).
    2. Inside the passing WER band [0, max_wer], WER and CER contribute ZERO bonus.
       Ranking among passing candidates is driven purely by speaker timbre, prosody,
       natural pausing, and perceptual audio aesthetics.
"""
from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import timbre as _timbre
except ImportError:
    from exp import timbre as _timbre  # type: ignore


# ==================================================================== Turkish text utils
_TR_PUNCT_MAP = str.maketrans({
    "’": "'", "‘": "'", "“": " ", "”": " ", '"': " ",
    "–": " ", "—": " ", "…": " ", ".": " ", ",": " ",
    ";": " ", ":": " ", "!": " ", "?": " ", "(": " ", ")": " ",
    "-": " ", "_": " ", "/": " ",
})

_PHANTOM_FILLERS = frozenset({
    "ö", "öö", "ööö", "e", "ee", "eee", "ı", "ıı", "a", "aa", "o", "oo", "u", "uu", "ü", "üü",
    "öh", "eh", "ıh", "uh", "hm", "hmm",
})


def normalize_tr_text(text: str) -> str:
    """Turkish-aware lowercase normalization (İ->i, I->ı) stripping punctuation."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = s.replace("İ", "i").replace("I", "ı").lower().translate(_TR_PUNCT_MAP)
    return " ".join(s.split())


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def check_clip_start(ref_text: str, hyp_text: str) -> Tuple[bool, str]:
    """Detect clip-start pathologies, especially `ö`-initial phantom syllables,
    spurious leading filler syllables, and dropped opening words.

    Returns (ok: bool, reason: str).
    """
    ref = normalize_tr_text(ref_text)
    hyp = normalize_tr_text(hyp_text)
    if not ref:
        return (bool(hyp), "empty_hypothesis" if not hyp else "ok")
    if not hyp:
        return False, "empty_hypothesis"

    ref_words = ref.split()
    hyp_words = hyp.split()
    rw0, hw0 = ref_words[0], hyp_words[0]

    # 1. Classic Turkish codec/flow artifact: phantom leading 'ö' syllable when ref does not start with 'ö'
    if hw0.startswith("ö") and not rw0.startswith("ö"):
        return False, "phantom_o_umlaut_start"

    # 2. Spurious 1-3 char filler token inserted before the actual first word
    if len(hyp_words) >= 2 and hw0 in _PHANTOM_FILLERS and rw0 != hw0:
        if hyp_words[1].startswith(rw0[:2]) or _levenshtein(hyp_words[1], rw0) <= 1:
            return False, "phantom_filler_start"

    # 3. Dropped opening word: hyp starts directly on ref's second word
    if len(ref_words) >= 2 and rw0 != ref_words[1]:
        if hw0 == ref_words[1] and _levenshtein(hw0, rw0) >= max(2, len(rw0) // 2):
            return False, "dropped_first_word"

    # 4. Joined phantom prefix (e.g. "ömerhaba" or "eemerhaba" for "merhaba")
    if len(hw0) > len(rw0) and hw0.endswith(rw0) and len(hw0) - len(rw0) <= 3:
        prefix = hw0[:-len(rw0)]
        if prefix and not rw0.startswith(prefix):
            return False, "phantom_prefix_joined"

    # 5. Severe opening divergence: first character differs AND edit distance on first word is large
    if hw0[0] != rw0[0]:
        dist = _levenshtein(hw0[:len(rw0)], rw0)
        if len(rw0) >= 3 and dist > max(1, len(rw0) // 3):
            return False, "clip_start_mismatch"
        if len(rw0) <= 2 and dist >= len(rw0):
            return False, "clip_start_mismatch"

    return True, "ok"


def count_expected_pauses(text: str, default_per_sent: float = 1.0) -> float:
    """Estimate expected internal pauses from Turkish punctuation, falling back to default_per_sent."""
    if not text:
        return float(default_per_sent)
    internal_marks = re.findall(r"[,;:.!?](?=\s+\S)", text.strip())
    if internal_marks:
        return float(len(internal_marks))
    n_chars = len(normalize_tr_text(text))
    if n_chars < 20:
        return 0.0
    return float(default_per_sent)


# ==================================================================== lightweight audio prosody
def measure_clip_prosody(wav: np.ndarray, sr: int = 24000, text: Optional[str] = None) -> Dict[str, float]:
    """Compute lightweight prosody & pause stats without requiring heavy external models.

    Returns dict with: dur_s, pauses, pause_s, max_pause_s, voiced, f0_med, pitch_sd_st,
    and chars_per_s (if text is given).
    """
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return dict(dur_s=0.0, pauses=0.0, pause_s=0.0, max_pause_s=0.0, voiced=0.0, f0_med=0.0, pitch_sd_st=0.0)

    hop = max(1, int(round(sr * 0.01)))      # 10 ms hop
    win = max(hop, int(round(sr * 0.0427)))  # ~42.7 ms window (1024 @ 24 kHz)
    n_frames = max(1, (len(x) - win) // hop + 1)
    if len(x) < win:
        x_pad = np.pad(x, (0, win - len(x)))
        n_frames = 1
    else:
        x_pad = x

    rms = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = x_pad[i * hop:i * hop + win]
        rms[i] = math.sqrt(float(np.mean(seg * seg)) + 1e-12)

    peak = float(rms.max())
    if peak < 1e-5:
        return dict(dur_s=0.0, pauses=0.0, pause_s=0.0, max_pause_s=0.0, voiced=0.0, f0_med=0.0, pitch_sd_st=0.0)

    thr = 0.1 * peak
    on = np.where(rms > thr)[0]
    if len(on) == 0:
        return dict(dur_s=0.0, pauses=0.0, pause_s=0.0, max_pause_s=0.0, voiced=0.0, f0_med=0.0, pitch_sd_st=0.0)

    core_low = rms[on[0]:on[-1] + 1] < thr
    runs: List[int] = []
    cur = 0
    for is_low in core_low:
        if is_low:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)

    pause_durs = [r * 0.01 for r in runs if r * 0.01 >= 0.15]
    max_pause_s = float(max(runs) * 0.01) if runs else 0.0
    dur_s = float((on[-1] - on[0] + 1) * 0.01)

    # Fast normalized autocorrelation pitch tracker (60-400 Hz)
    min_lag = max(1, int(sr / 400.0))
    max_lag = min(win - 1, int(sr / 60.0))
    f0_vals: List[float] = []
    voiced_flags = np.zeros(n_frames, dtype=bool)
    if max_lag > min_lag:
        for i in range(n_frames):
            if rms[i] <= thr:
                continue
            seg = x_pad[i * hop:i * hop + win]
            seg = seg - seg.mean()
            energy = float(np.dot(seg, seg))
            if energy <= 1e-10:
                continue
            ac = np.correlate(seg, seg, mode="full")[win - 1:]
            ac = ac / (energy + 1e-12)
            sub = ac[min_lag:max_lag + 1]
            idx = int(np.argmax(sub))
            if sub[idx] >= 0.45:
                voiced_flags[i] = True
                f0_vals.append(sr / float(min_lag + idx))

    if len(f0_vals) >= 5:
        v = np.asarray(f0_vals, dtype=np.float64)
        f0_med = float(np.median(v))
        st = 12.0 * np.log2(v / max(f0_med, 1e-6))
        pitch_sd_st = float(np.std(st))
    elif f0_vals:
        f0_med = float(np.median(f0_vals))
        pitch_sd_st = 0.0
    else:
        f0_med = 0.0
        pitch_sd_st = 0.0

    out = dict(
        dur_s=dur_s,
        pauses=float(len(pause_durs)),
        pause_s=float(sum(pause_durs)),
        max_pause_s=max_pause_s,
        voiced=float(voiced_flags.mean()),
        f0_med=f0_med,
        pitch_sd_st=pitch_sd_st,
    )
    if text is not None:
        n_chars = len(normalize_tr_text(text))
        if n_chars > 0 and dur_s > 0:
            out["chars_per_s"] = float(n_chars / dur_s)
    return out


# ==================================================================== core dataclasses
@dataclass
class TargetVoiceProfile:
    """Acoustic & prosodic profile calibrated to Alperen's real Turkish recordings."""
    cps: float = 17.7
    cps_sd: float = 2.5
    pitch_sd_st: float = 3.16
    pitch_sd_tol: float = 0.8
    pause_per_sent: float = 1.0
    voiced_target: float = 0.68
    f0_band: Tuple[float, float] = (75.0, 220.0)
    timbre_ref: Optional[Tuple[np.ndarray, np.ndarray]] = None

    @classmethod
    def from_wav_folder(cls, folder: str, **overrides: Any) -> "TargetVoiceProfile":
        ref = _timbre.load_reference(folder)
        return cls(timbre_ref=ref, **overrides)


# Sign convention for canonical reward features:
#   +1 => higher feature value increases reward
#   -1 => lower feature value increases reward (distance / error metrics)
FEATURE_SIGNS: Dict[str, float] = {
    "timbre_z": -1.0,
    "wavlm_sim": 1.0,
    "pace_err": -1.0,
    "pitch_err": -1.0,
    "pause_match": 1.0,
    "utmos": 1.0,
    "aesthetics_ce": 1.0,
    "aesthetics_pq": 1.0,
}

DEFAULT_FEATURE_KEYS: Tuple[str, ...] = tuple(FEATURE_SIGNS.keys())


@dataclass
class RewardWeights:
    """Non-negative magnitude weights for the naturalness-first composite reward.

    Error terms (`timbre_z`, `pace_err`, `pitch_err`) are subtracted; quality terms
    (`wavlm_sim`, `pause_match`, `utmos`, `aesthetics_ce`, `aesthetics_pq`) are added.
    WER / CER are intentionally ABSENT — they only govern the hard pass/fail gate.
    """
    timbre_z: float = 1.0
    wavlm_sim: float = 1.2
    pace_err: float = 0.6
    pitch_err: float = 0.6
    pause_match: float = 0.8
    utmos: float = 0.5
    aesthetics_ce: float = 0.4
    aesthetics_pq: float = 0.3

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, float]) -> "RewardWeights":
        valid = {k: float(v) for k, v in d.items() if k in FEATURE_SIGNS}
        return cls(**valid)


@dataclass
class HardGateConfig:
    """Hard intelligibility & acoustic pathology gate thresholds."""
    max_wer: float = 0.06
    max_cer: float = 0.035
    max_dead_pause_s: float = 1.0
    min_dur_s: float = 0.15
    runaway_base_s: float = 2.0
    runaway_per_char_s: float = 0.11
    min_voiced: float = 0.25
    fail_penalty: float = 10.0


@dataclass
class RewardResult:
    passed: bool
    total_reward: float
    fail_reasons: List[str] = field(default_factory=list)
    components: Dict[str, float] = field(default_factory=dict)
    features: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ==================================================================== candidate scoring
def derive_reward_features(
    metrics: Mapping[str, Any],
    profile: Optional[TargetVoiceProfile] = None,
    *,
    ref_text: Optional[str] = None,
    wav: Optional[np.ndarray] = None,
    sr: int = 24000,
) -> Dict[str, float]:
    """Extract canonical reward feature dictionary from raw metrics (and optional wav)."""
    prof = profile or TargetVoiceProfile()
    m = dict(metrics)

    # Optional waveform feature augmentation
    if wav is not None:
        if "timbre_z" not in m and prof.timbre_ref is not None:
            m["timbre_z"] = _timbre.timbre_z(wav, sr, prof.timbre_ref)["z_score"]
        need_pros = any(k not in m for k in ("dur_s", "pauses", "pitch_sd_st", "voiced", "f0_med"))
        if need_pros:
            pros = measure_clip_prosody(wav, sr, text=ref_text)
            for k, v in pros.items():
                m.setdefault(k, v)

    feats: Dict[str, float] = {}

    if m.get("timbre_z") is not None and math.isfinite(float(m["timbre_z"])):
        feats["timbre_z"] = float(m["timbre_z"])

    if m.get("wavlm_sim") is not None and math.isfinite(float(m["wavlm_sim"])):
        feats["wavlm_sim"] = float(m["wavlm_sim"])

    if m.get("pace_err") is not None and math.isfinite(float(m["pace_err"])):
        feats["pace_err"] = float(m["pace_err"])
    else:
        cps = m.get("cps", m.get("chars_per_s"))
        if cps is not None and math.isfinite(float(cps)):
            feats["pace_err"] = abs(float(cps) - prof.cps) / max(prof.cps_sd, 1e-6)

    if m.get("pitch_err") is not None and math.isfinite(float(m["pitch_err"])):
        feats["pitch_err"] = float(m["pitch_err"])
    elif m.get("pitch_sd_st") is not None and math.isfinite(float(m["pitch_sd_st"])):
        feats["pitch_err"] = abs(float(m["pitch_sd_st"]) - prof.pitch_sd_st) / max(prof.pitch_sd_tol, 1e-6)

    if m.get("pause_match") is not None and math.isfinite(float(m["pause_match"])):
        feats["pause_match"] = float(m["pause_match"])
    elif m.get("pauses") is not None and math.isfinite(float(m["pauses"])):
        exp_pauses = m.get("expected_pauses")
        if exp_pauses is None:
            exp_pauses = count_expected_pauses(ref_text, prof.pause_per_sent) if ref_text else prof.pause_per_sent
        feats["pause_match"] = math.exp(-abs(float(m["pauses"]) - float(exp_pauses)))

    if m.get("utmos") is not None and math.isfinite(float(m["utmos"])):
        feats["utmos"] = float(m["utmos"])

    if m.get("aesthetics_ce") is not None and math.isfinite(float(m["aesthetics_ce"])):
        feats["aesthetics_ce"] = float(m["aesthetics_ce"])

    if m.get("aesthetics_pq") is not None and math.isfinite(float(m["aesthetics_pq"])):
        feats["aesthetics_pq"] = float(m["aesthetics_pq"])

    return feats


def score_candidate(
    metrics: Optional[Mapping[str, Any]] = None,
    profile: Optional[TargetVoiceProfile] = None,
    weights: Optional[RewardWeights] = None,
    gate: Optional[HardGateConfig] = None,
    *,
    ref_text: Optional[str] = None,
    hyp_text: Optional[str] = None,
    wav: Optional[np.ndarray] = None,
    sr: int = 24000,
    **kwargs: Any,
) -> RewardResult:
    """Score a TTS rollout candidate using the naturalness-first composite reward.

    Can be called with a `metrics` dict, keyword arguments, or both.
    WER/CER are checked ONLY in the hard pass/fail gate and add ZERO bonus inside
    the passing band [0, max_wer].
    """
    prof = profile or TargetVoiceProfile()
    w = weights or RewardWeights()
    g = gate or HardGateConfig()

    m: Dict[str, Any] = {}
    if metrics is not None:
        m.update(metrics)
    m.update(kwargs)

    ref = ref_text if ref_text is not None else m.get("ref_text", m.get("text"))
    hyp = hyp_text if hyp_text is not None else m.get("hyp_text", m.get("asr_text"))

    # Augment from waveform if supplied
    if wav is not None:
        pros = measure_clip_prosody(wav, sr, text=ref)
        for k, v in pros.items():
            m.setdefault(k, v)
        if "timbre_z" not in m and prof.timbre_ref is not None:
            m["timbre_z"] = _timbre.timbre_z(wav, sr, prof.timbre_ref)["z_score"]

    # ---------------- 1. Hard pass/fail intelligibility & pathology gate ----------------
    fail_reasons: List[str] = []

    wer_val = m.get("wer")
    if wer_val is not None:
        if not math.isfinite(float(wer_val)) or float(wer_val) > g.max_wer:
            fail_reasons.append(f"wer_exceeded:{float(wer_val):.4f}>{g.max_wer:.4f}")

    cer_val = m.get("cer")
    if cer_val is not None:
        if not math.isfinite(float(cer_val)) or float(cer_val) > g.max_cer:
            fail_reasons.append(f"cer_exceeded:{float(cer_val):.4f}>{g.max_cer:.4f}")

    clip_start_ok = m.get("clip_start_ok")
    if clip_start_ok is False:
        fail_reasons.append("clip_start_mismatch")
    elif clip_start_ok is None and ref is not None and hyp is not None:
        ok_start, start_reason = check_clip_start(ref, hyp)
        if not ok_start:
            fail_reasons.append(f"clip_start:{start_reason}")

    n_chars = m.get("n_chars")
    if n_chars is None and ref is not None:
        n_chars = len(normalize_tr_text(ref))

    dur_s = m.get("dur_s", m.get("duration_s"))
    if dur_s is not None:
        d_val = float(dur_s)
        if not math.isfinite(d_val) or d_val < g.min_dur_s:
            fail_reasons.append(f"empty_or_short_duration:{d_val:.3f}s")
        elif n_chars is not None:
            max_dur = g.runaway_base_s + g.runaway_per_char_s * float(n_chars)
            if d_val > max_dur:
                fail_reasons.append(f"runaway_duration:{d_val:.2f}s>{max_dur:.2f}s")

    max_pause_s = m.get("max_pause_s")
    if max_pause_s is not None and float(max_pause_s) > g.max_dead_pause_s:
        fail_reasons.append(f"dead_pause:{float(max_pause_s):.2f}s>{g.max_dead_pause_s:.2f}s")

    voiced = m.get("voiced")
    if voiced is not None and float(voiced) < g.min_voiced:
        fail_reasons.append(f"low_voiced:{float(voiced):.2f}<{g.min_voiced:.2f}")

    f0_med = m.get("f0_med")
    if f0_med is not None:
        f0_v = float(f0_med)
        lo_f0, hi_f0 = prof.f0_band
        if not math.isfinite(f0_v) or f0_v < lo_f0 or f0_v > hi_f0:
            fail_reasons.append(f"f0_out_of_band:{f0_v:.1f}Hz_not_in_[{lo_f0:.0f},{hi_f0:.0f}]")

    passed = len(fail_reasons) == 0

    # ---------------- 2. Naturalness-first composite score (WER-flat!) ----------------
    feats = derive_reward_features(m, prof, ref_text=ref)
    w_dict = w.to_dict()
    components: Dict[str, float] = {}
    nat_total = 0.0
    for key, sign in FEATURE_SIGNS.items():
        if key in feats:
            contrib = sign * float(w_dict[key]) * float(feats[key])
            components[key] = float(contrib)
            nat_total += contrib

    if passed:
        total_reward = float(nat_total)
    else:
        penalty = g.fail_penalty * float(len(fail_reasons))
        components["gate_penalty"] = -float(penalty)
        total_reward = float(nat_total - penalty)

    return RewardResult(
        passed=passed,
        total_reward=total_reward,
        fail_reasons=fail_reasons,
        components=components,
        features=feats,
    )


# ==================================================================== preference pair builder
def _extract_result(
    item: Mapping[str, Any],
    profile: Optional[TargetVoiceProfile],
    weights: Optional[RewardWeights],
    gate: Optional[HardGateConfig],
) -> RewardResult:
    existing = item.get("reward_result")
    if isinstance(existing, RewardResult):
        return existing
    if "passed" in item and "total_reward" in item and profile is None and weights is None and gate is None:
        return RewardResult(
            passed=bool(item["passed"]),
            total_reward=float(item["total_reward"]),
            fail_reasons=list(item.get("fail_reasons", ())),
            components=dict(item.get("components", {})),
            features=dict(item.get("features", {})),
        )
    return score_candidate(item, profile=profile, weights=weights, gate=gate)


def build_preference_pairs(
    grouped_rollouts: Union[Mapping[Any, Sequence[Mapping[str, Any]]], Sequence[Sequence[Mapping[str, Any]]]],
    min_margin: float = 0.25,
    *,
    profile: Optional[TargetVoiceProfile] = None,
    weights: Optional[RewardWeights] = None,
    gate: Optional[HardGateConfig] = None,
    include_pathology: bool = True,
    max_pairs_per_group: Optional[int] = None,
    strategy: str = "best_contrasts",
) -> List[Dict[str, Any]]:
    """Construct `(y_win, y_lose)` preference pairs from grouped rollouts.

    Rules:
      - `y_win` MUST pass the hard gate.
      - `y_win.total_reward - y_lose.total_reward >= min_margin`.
      - Supports BOTH passing-vs-passing naturalness contrasts (`pair_type='naturalness'`)
        AND passing-vs-failing pathology contrasts (`pair_type='pathology'`).
      - `strategy='best_contrasts'`: pairs top passing winner with lowest-scoring passing
        loser (if margin >= min_margin) and worst failing pathology loser (if include_pathology),
        then remaining valid pairs sorted by margin up to `max_pairs_per_group`.
      - `strategy='all'`: emits every valid `(win, lose)` pair in the group.
    """
    if isinstance(grouped_rollouts, Mapping):
        groups = list(grouped_rollouts.items())
    else:
        groups = [(i, g) for i, g in enumerate(grouped_rollouts)]

    pairs: List[Dict[str, Any]] = []
    for gid, rollouts in groups:
        scored: List[Tuple[RewardResult, Mapping[str, Any]]] = [
            (_extract_result(r, profile, weights, gate), r) for r in rollouts
        ]
        passing = sorted([(res, r) for res, r in scored if res.passed], key=lambda x: x[0].total_reward, reverse=True)
        failing = sorted([(res, r) for res, r in scored if not res.passed], key=lambda x: x[0].total_reward)

        if not passing:
            continue

        group_pairs: List[Dict[str, Any]] = []

        def _make_pair(w_res: RewardResult, w_item: Mapping[str, Any], l_res: RewardResult, l_item: Mapping[str, Any]) -> Dict[str, Any]:
            return dict(
                group_id=gid,
                pair_type="naturalness" if l_res.passed else "pathology",
                margin=float(w_res.total_reward - l_res.total_reward),
                winner=w_item,
                loser=l_item,
                winner_reward=float(w_res.total_reward),
                loser_reward=float(l_res.total_reward),
                winner_features=dict(w_res.features),
                loser_features=dict(l_res.features),
                loser_fail_reasons=list(l_res.fail_reasons),
            )

        if strategy == "all":
            for i, (w_res, w_item) in enumerate(passing):
                for l_res, l_item in passing[i + 1:]:
                    if w_res.total_reward - l_res.total_reward >= min_margin:
                        group_pairs.append(_make_pair(w_res, w_item, l_res, l_item))
                if include_pathology:
                    for l_res, l_item in failing:
                        if w_res.total_reward - l_res.total_reward >= min_margin:
                            group_pairs.append(_make_pair(w_res, w_item, l_res, l_item))
            group_pairs.sort(key=lambda p: p["margin"], reverse=True)
        elif strategy == "best_contrasts":
            best_res, best_item = passing[0]
            # 1. Passing-vs-passing naturalness contrast (prefer widest naturalness gap)
            nat_candidates = [
                (l_res, l_item) for l_res, l_item in reversed(passing[1:])
                if best_res.total_reward - l_res.total_reward >= min_margin
            ]
            if nat_candidates:
                l_res, l_item = nat_candidates[0]
                group_pairs.append(_make_pair(best_res, best_item, l_res, l_item))
            # 2. Passing-vs-pathology contrast
            if include_pathology and failing:
                l_res, l_item = failing[0]
                if best_res.total_reward - l_res.total_reward >= min_margin:
                    group_pairs.append(_make_pair(best_res, best_item, l_res, l_item))
            # 3. Any additional passing contrasts if budget allows
            if max_pairs_per_group is None or len(group_pairs) < max_pairs_per_group:
                for l_res, l_item in nat_candidates[1:]:
                    group_pairs.append(_make_pair(best_res, best_item, l_res, l_item))
        else:
            raise ValueError(f"Unknown pair strategy: {strategy!r}")

        if max_pairs_per_group is not None:
            group_pairs = group_pairs[:max_pairs_per_group]
        pairs.extend(group_pairs)

    return pairs


# ==================================================================== Bradley-Terry calibration
def _load_pref_records(prefs_jsonl: Union[str, os.PathLike, Iterable[Mapping[str, Any]]]) -> List[Mapping[str, Any]]:
    if isinstance(prefs_jsonl, (str, os.PathLike)):
        records: List[Mapping[str, Any]] = []
        with open(prefs_jsonl, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
    return list(prefs_jsonl)


def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _fit_l2_logistic_newton(
    X: np.ndarray,
    l2: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> Tuple[np.ndarray, float]:
    """Minimize sum_i log(1 + exp(-w^T x_i)) + 0.5 * l2 * ||w||^2 via damped Newton-Raphson.

    Strictly convex for l2 > 0; pure NumPy, zero sklearn/scipy dependency.
    Returns (w, final_loss).
    """
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    eye = np.eye(d, dtype=np.float64)

    def obj(theta: np.ndarray) -> float:
        z = X @ theta
        # log(1 + exp(-z)) = logaddexp(0, -z)
        return float(np.sum(np.logaddexp(0.0, -z)) + 0.5 * l2 * float(np.dot(theta, theta)))

    cur_loss = obj(w)
    for _ in range(max_iter):
        z = X @ w
        p = _sigmoid_np(z)
        grad = -(X.T @ (1.0 - p)) + l2 * w
        if float(np.linalg.norm(grad, ord=np.inf)) < tol:
            break
        s = np.maximum(p * (1.0 - p), 1e-12)
        H = (X.T * s) @ X + l2 * eye
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H + 1e-6 * eye, grad, rcond=None)[0]

        # Armijo backtracking line search
        alpha = 1.0
        g_dot_s = float(np.dot(grad, step))
        while alpha > 1e-8:
            cand = w - alpha * step
            cand_loss = obj(cand)
            if cand_loss <= cur_loss - 1e-4 * alpha * g_dot_s:
                w, cur_loss = cand, cand_loss
                break
            alpha *= 0.5
        else:
            break
        if float(np.linalg.norm(alpha * step)) < tol:
            break

    return w, cur_loss


def fit_reward_weights_from_prefs(
    prefs_jsonl: Union[str, os.PathLike, Iterable[Mapping[str, Any]]],
    feature_keys: Optional[Sequence[str]] = None,
    *,
    l2: float = 1.0,
    profile: Optional[TargetVoiceProfile] = None,
    non_negative: bool = False,
    return_details: bool = False,
) -> Union[RewardWeights, Tuple[RewardWeights, Dict[str, Any]]]:
    """Fit Bradley-Terry `RewardWeights` from Alperen's human A/B preference records.

    Accepts either a path to `preferences.jsonl` (matching `exp/pref_studio.py`'s export schema)
    or an iterable of dicts with `winner_features` and `loser_features` (skipping ties).

    Sign convention matches `RewardWeights`:
      For each canonical error key (`timbre_z`, `pace_err`, `pitch_err`), the feature difference
      is sign-flipped so a positive learned weight means "penalize larger error".
    """
    keys = tuple(feature_keys) if feature_keys is not None else DEFAULT_FEATURE_KEYS
    records = _load_pref_records(prefs_jsonl)
    prof = profile or TargetVoiceProfile()

    rows: List[List[float]] = []
    for rec in records:
        choice = str(rec.get("choice", "")).strip().lower()
        if choice in ("tie", "both_bad", "skip", "none"):
            continue
        wf_raw = rec.get("winner_features")
        lf_raw = rec.get("loser_features")
        if not isinstance(wf_raw, Mapping) or not isinstance(lf_raw, Mapping):
            continue
        ref = rec.get("text")
        wf = dict(wf_raw)
        lf = dict(lf_raw)
        # Auto-derive canonical features (e.g. pace_err, pitch_err, pause_match) if raw prosody supplied
        derived_w = derive_reward_features(wf, prof, ref_text=ref)
        derived_l = derive_reward_features(lf, prof, ref_text=ref)
        for k, v in derived_w.items():
            wf.setdefault(k, v)
        for k, v in derived_l.items():
            lf.setdefault(k, v)

        diff_row: List[float] = []
        valid_row = False
        for k in keys:
            sign = FEATURE_SIGNS.get(k, 1.0)
            wv = wf.get(k)
            lv = lf.get(k)
            if wv is not None and lv is not None and math.isfinite(float(wv)) and math.isfinite(float(lv)):
                diff_row.append(sign * (float(wv) - float(lv)))
                valid_row = True
            else:
                diff_row.append(0.0)
        if valid_row:
            rows.append(diff_row)

    if not rows:
        raise ValueError("No valid non-tie preference pairs with usable features found")

    X = np.asarray(rows, dtype=np.float64)
    w_vec, final_loss = _fit_l2_logistic_newton(X, l2=max(float(l2), 1e-6))
    if non_negative:
        w_vec = np.maximum(w_vec, 0.0)

    preds = (X @ w_vec) > 0.0
    acc = float(np.mean(preds))
    coef = {k: float(v) for k, v in zip(keys, w_vec)}

    # Populate RewardWeights (zero out canonical keys not included in feature_keys if subset fitted?
    # Keep default for keys not in `keys` only if not fitted; actually setting fitted keys over defaults is cleanest.)
    base = RewardWeights().to_dict()
    for k in base:
        if k in coef:
            base[k] = coef[k]
    learned = RewardWeights(**base)

    if return_details:
        return learned, dict(coef=coef, accuracy=acc, n_pairs=len(rows), loss=final_loss, feature_keys=list(keys))
    return learned
