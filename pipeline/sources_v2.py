"""Data Engine v2: multi-source open Turkish speech ingestion, naturalness-preserving
preprocessing, LeakCheck v2, TTS-contamination filtering, mixture planning, and
resumable v4 feature caching (AudioVAE2 25Hzx64 or Mel 93.75Hzx100).

Compatible with:
  - src/tr_normalize.py  (Turkish text normalization)
  - pipeline/core.py     (LeakCheck, plain, audio conventions)
  - exp/audiovae2.py     (frozen AudioVAE2 25 Hz x 64 -> 48 kHz)
  - exp/lab_v4_codec.py  (Clips .npz shard format: feat, lens, text, text_lens, speaker)

All third-party ML/Hub packages (pyarrow, huggingface_hub, datasets, transformers) are
imported lazily so offline workflows and unit tests run with zero GPU or network access.
"""
from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import math
import os
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.signal import resample_poly

from src.common import FEMALE, MALE, ME, SR, encode_text, norm_text
from src.tr_normalize import normalize_turkish, tr_lower
from pipeline.core import LeakCheck, plain

# ---------------------------------------------------------------------------
# Constants & source registry (open licences only)
# ---------------------------------------------------------------------------
TARGET_DBFS = -20.0
ANTALIA_EVAL_REPO = 'cloud0day3/antalia-eval'
FREYA_EVAL_REPO = 'freyavoice/freya-tr-eval'
TTS_DETECTOR_REPO = 'cloud0day3/tts-contamination-detector'

VAE_FPS, VAE_DIM = 25.0, 64
MEL_FPS, MEL_DIM = 93.75, 100

DEFAULT_SYNTH_FRAC = 0.60
DEFAULT_REAL_FRAC = 0.40
DEFAULT_REAL_SUBWEIGHTS: Dict[str, float] = {
    'alania_captions': 0.40,
    'freya_yodas': 0.25,
    'emotional_tr': 0.15,
    'tsc_clean': 0.12,
    'antalia_voice': 0.08,
}

SOURCES: Dict[str, Dict[str, Any]] = {
    'alania_captions': {
        'repo': 'cloud0day3/alania-speech-captions-tr',
        'audio_repo': 'espnet/yodas3.1',
        'licence': 'CC-BY-3.0',
        'kind': 'real',
        'sample_rate': 24000,
        'needs_contamination_check': True,
        'studio': False,
        'hours_approx': 385,
        'description': 'Alania speech captions joined with YODAS3.1 real Turkish speech via byte-range tar index',
    },
    'freya_yodas': {
        'repo': 'freyavoice/yz50-yodas-tr-1000h',
        'licence': 'CC-BY-3.0',
        'kind': 'real',
        'sample_rate': 24000,
        'needs_contamination_check': True,
        'studio': False,
        'hours_approx': 1000,
        'description': 'Freya filtered YODAS-TR 1000h real Turkish speech',
    },
    'antalia_voice': {
        'repo': 'cloud0day3/antalia-voice-corpus',
        'licence': 'CC-BY-4.0',
        'kind': 'real',
        'sample_rate': 48000,
        'needs_contamination_check': False,
        'studio': True,
        'hours_approx': 5,
        'description': 'Studio 48kHz Turkish monologues/dialogues with natural pauses',
    },
    'emotional_tr': {
        'repo': 'atasoglu/turkish-emotional-speech-100h',
        'licence': 'Apache-2.0',
        'kind': 'real',
        'sample_rate': 48000,
        'needs_contamination_check': False,
        'studio': True,
        'hours_approx': 100,
        'description': '48kHz Turkish emotional speech (8 emotions + 4 styles)',
    },
    'tsc_clean': {
        'repo': 'KaanAydinli/tsc-tr-filtered-94h-clean',
        'licence': 'MIT',
        'kind': 'real',
        'sample_rate': 16000,
        'needs_contamination_check': False,
        'studio': False,
        'hours_approx': 94,
        'description': 'Filtered clean subset of ISSAI Turkish Speech Corpus (MIT)',
    },
    'alania_synth': {
        'repo': 'cloud0day3/alania-synthetic-speech-tr',
        'licence': 'CC-BY-4.0',
        'kind': 'synthetic',
        'sample_rate': 24000,
        'needs_contamination_check': False,
        'studio': True,
        'hours_approx': 3411,
        'description': 'Alania synthetic Turkish speech corpus (shard-selectable)',
    },
    'omnivoice_tr': {
        'repo': 'SynDataLab-EN/omnivoice-tr',
        'licence': 'CC-BY-4.0',
        'kind': 'real',
        'sample_rate': 24000,
        'needs_contamination_check': False,
        'studio': True,
        'hours_approx': 61,
        'description': 'Conversational Turkish with hesitations, sighs, and natural pauses (~1.0/sent)',
    },
}

_APPROVED_LICENCE_PAT = re.compile(
    r'^(?:'
    r'mit|apache[\s-]?2(?:\.0)?|bsd[\s-]?(?:2|3)[\s-]?clause|'
    r'cc0(?:[\s-]?1\.0)?|public[\s-]?domain|'
    r'cc[\s-]?by(?:[\s-]?sa|[\s-]?nc|[\s-]?nc[\s-]?sa)?(?:[\s-]?\d\.\d)?(?:\s*\([^)]*\))?'
    r')$',
    re.IGNORECASE,
)


def is_open_licence(licence: Optional[str], *, allow_own: bool = False) -> bool:
    """Return True iff `licence` is an explicit, derivatives-allowed open licence."""
    if not licence or not isinstance(licence, str):
        return False
    low = licence.strip().lower()
    if not low or low in ('unknown', 'undeclared', 'none', 'proprietary', 'all rights reserved'):
        return False
    if allow_own and low in ('own', 'own recording', 'self'):
        return True
    if re.search(r'(?:^|[-/\s])nd(?:$|[-/\s])', low):
        return False
    m = re.search(r'creativecommons\.org/(licenses|publicdomain)/([a-z0-9+-]+)', low)
    if m:
        return 'nd' not in m.group(2).split('-')
    return bool(_APPROVED_LICENCE_PAT.match(low))


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class RawClip:
    key: str
    audio: Union[np.ndarray, bytes, Callable[[], Tuple[np.ndarray, int]]]
    sr: int
    text: str
    source: str
    licence: str
    kind: str = 'real'  # 'real' or 'synthetic'
    speaker: Optional[int] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PreparedClip:
    key: str
    wav: np.ndarray
    sr: int
    text: str
    text_raw: str
    speaker: int
    source: str
    kind: str
    licence: str
    style_tags: List[str]
    metadata: Dict[str, Any]


@dataclass
class PrepConfig:
    target_sr: int = SR
    edge_pad_ms: float = 80.0          # Keep 60-100 ms natural onset/offset breath
    min_s: float = 0.8
    max_s: float = 16.0
    max_chars: int = 320
    min_cps: float = 4.5
    max_cps: float = 25.0
    min_snr_db: float = 15.0
    min_bw_hz: float = 0.0             # Optional measured/metadata bandwidth floor (e.g. 16000 for alania_captions)
    max_clip_frac: float = 0.002
    require_contamination_filter: bool = True
    allow_own_licence: bool = False
    normalize_text: bool = True
    preserve_punct: bool = True

    def __post_init__(self) -> None:
        if not (60.0 <= self.edge_pad_ms <= 100.0):
            raise ValueError(f'edge_pad_ms must stay in [60, 100] ms to preserve onset/offset breath, got {self.edge_pad_ms}')


# ---------------------------------------------------------------------------
# Benchmark LeakCheck v2 (Freya-TR-Eval + Antalia-eval + validation texts)
# ---------------------------------------------------------------------------
def _canonical_word_forms(text: str) -> List[List[str]]:
    """Return canonical word lists for both plain and Turkish-normalized forms."""
    forms: List[List[str]] = []
    if not text or not text.strip():
        return forms
    p1 = plain(text).split()
    if p1:
        forms.append(p1)
    norm = normalize_turkish(text, preserve_punct=False, lowercase=True)
    p2 = re.sub(r"['’]", '', norm)
    p2_words = re.sub(r'[^\w ]', ' ', p2).split()
    if p2_words and p2_words != p1:
        forms.append(p2_words)
    return forms


class LeakCheckV2(LeakCheck):
    """Benchmark contamination checker covering Freya-TR-Eval, Antalia-eval, and val sets.

    Matches identical sentences OR any shared 5-word n-gram across both plain text
    and Turkish-normalized text (so '02.09.2024' matches 'iki Eylül iki bin yirmi dört',
    and 'İSTANBUL' matches 'istanbul').
    """

    def __init__(self, sentences: Iterable[str] = (), *, named_sets: Optional[Dict[str, Iterable[str]]] = None) -> None:
        self.full: set[str] = set()
        self.grams: set[Tuple[str, ...]] = set()
        self.by_source_full: Dict[str, str] = {}
        self.by_source_grams: Dict[Tuple[str, ...], str] = {}
        self.counts: Dict[str, int] = {}

        if sentences:
            self.add_sentences(sentences, source='default')
        if named_sets:
            for name, texts in named_sets.items():
                self.add_sentences(texts, source=name)

    def add_sentences(self, sentences: Iterable[str], source: str = 'custom') -> int:
        n = 0
        for t in sentences:
            if not t or not str(t).strip():
                continue
            n += 1
            for w in _canonical_word_forms(str(t)):
                joined = ' '.join(w)
                self.full.add(joined)
                self.by_source_full.setdefault(joined, source)
                for i in range(len(w) - 4):
                    g = tuple(w[i:i + 5])
                    self.grams.add(g)
                    self.by_source_grams.setdefault(g, source)
        self.counts[source] = self.counts.get(source, 0) + n
        return n

    def match_source(self, text: str) -> Optional[str]:
        """Return the name of the leaking benchmark/val set, or None if clean."""
        for w in _canonical_word_forms(text):
            joined = ' '.join(w)
            if joined in self.full:
                return self.by_source_full.get(joined, 'default')
            for i in range(len(w) - 4):
                g = tuple(w[i:i + 5])
                if g in self.grams:
                    return self.by_source_grams.get(g, 'default')
        return None

    def hit(self, t: str) -> bool:
        return self.match_source(t) is not None


def _read_jsonl_texts(path: str) -> List[str]:
    out: List[str] = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                out.append(obj)
            elif isinstance(obj, dict):
                for k in ('text', 'prompt', 'text_spoken', 'sentence', 'transcript'):
                    if obj.get(k):
                        out.append(str(obj[k]))
                        break
    return out


def _write_jsonl_texts(path: str, texts: Sequence[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.part'
    with open(tmp, 'w', encoding='utf-8') as f:
        for t in texts:
            f.write(json.dumps({'text': t}, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def load_freya_eval(cache_dir: Optional[str] = None) -> List[str]:
    """Load Freya-TR-Eval benchmark sentences, using local cache_dir if available."""
    cache_path = os.path.join(cache_dir, 'freya_tr_eval.jsonl') if cache_dir else None
    if cache_path and os.path.exists(cache_path):
        return _read_jsonl_texts(cache_path)
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(FREYA_EVAL_REPO, 'freya_tr_eval.jsonl', repo_type='dataset')
    texts = _read_jsonl_texts(p)
    if cache_path:
        _write_jsonl_texts(cache_path, texts)
    return texts


def load_antalia_eval(cache_dir: Optional[str] = None) -> List[str]:
    """Load Antalia-eval (120 prompts) benchmark sentences, using local cache_dir if available."""
    cache_path = os.path.join(cache_dir, 'antalia_eval.jsonl') if cache_dir else None
    if cache_path and os.path.exists(cache_path):
        return _read_jsonl_texts(cache_path)

    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(HfApi().list_repo_files(ANTALIA_EVAL_REPO, repo_type='dataset'))
    texts: List[str] = []
    text_keys = ('text', 'prompt', 'text_spoken', 'sentence', 'transcript')

    jsonl_files = [f for f in files if f.endswith('.jsonl')]
    json_files = [f for f in files if f.endswith('.json') and 'dataset_infos' not in f]
    parquet_files = [f for f in files if f.endswith('.parquet')]
    csv_files = [f for f in files if f.endswith('.csv')]

    if jsonl_files:
        for fn in jsonl_files:
            p = hf_hub_download(ANTALIA_EVAL_REPO, fn, repo_type='dataset')
            texts.extend(_read_jsonl_texts(p))
    elif parquet_files:
        import pyarrow.parquet as pq
        for fn in parquet_files:
            p = hf_hub_download(ANTALIA_EVAL_REPO, fn, repo_type='dataset')
            tbl = pq.read_table(p)
            col = next((c for c in text_keys if c in tbl.column_names), None)
            if col:
                texts.extend(str(v) for v in tbl[col].to_pylist() if v)
    elif json_files:
        for fn in json_files:
            p = hf_hub_download(ANTALIA_EVAL_REPO, fn, repo_type='dataset')
            data = json.load(open(p, encoding='utf-8'))
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, str):
                        texts.append(item)
                    elif isinstance(item, dict):
                        for k in text_keys:
                            if item.get(k):
                                texts.append(str(item[k]))
                                break
    elif csv_files:
        import csv
        for fn in csv_files:
            p = hf_hub_download(ANTALIA_EVAL_REPO, fn, repo_type='dataset')
            with open(p, encoding='utf-8', newline='') as f:
                for row in csv.DictReader(f):
                    for k in text_keys:
                        if row.get(k):
                            texts.append(str(row[k]))
                            break
    else:
        raise RuntimeError(f'{ANTALIA_EVAL_REPO}: no supported prompt files found among {files[:20]}')

    if not texts:
        raise RuntimeError(f'{ANTALIA_EVAL_REPO}: loaded 0 eval prompts')
    if cache_path:
        _write_jsonl_texts(cache_path, texts)
    return texts


# Canonical me_read/val held-out sentences (synced with exp/codec_vs_mel_ceiling.HELD_OUT)
DEFAULT_HELD_OUT: Tuple[str, ...] = (
    'şimdi bir çözüm sunayım, lütfen bekleyin.',
    'hoş geldin, ne istiyorsun?',
    "mastercard'la ödeme yapmak gerçekten keyifli!",
    'memnuniyet anketi soruları nasıl olmalı?',
    'maksadın hâsıl olması için bir imkanın bulunması lazımdır.',
    "güvenilirlik ile ilgili blockchain'de ilk akla takılan soru kişilerin kendi gizliliği oluyor.",
    "batman'da doğan biri, fethiye'ye taşındı mı?",
    'şu anda on bir otuzdan sonra ilaç verilmemeli.',
)


def load_held_out_eval() -> List[str]:
    """Load me_read/val HELD_OUT sentences from exp/codec_vs_mel_ceiling.py (with safe offline fallback)."""
    try:
        from exp.codec_vs_mel_ceiling import HELD_OUT
        return list(HELD_OUT)
    except Exception:
        return list(DEFAULT_HELD_OUT)


def load_val_texts(paths: Sequence[str]) -> List[str]:
    """Load additional validation/held-out texts from .jsonl, .json, or plain .txt files."""
    out: List[str] = []
    text_keys = ('text', 'prompt', 'text_spoken', 'sentence', 'transcript')
    for path in paths:
        if not path:
            continue
        low = path.lower()
        if low.endswith('.jsonl'):
            out.extend(_read_jsonl_texts(path))
        elif low.endswith('.json'):
            with open(path, encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, str) and item.strip():
                        out.append(item.strip())
                    elif isinstance(item, dict):
                        for k in text_keys:
                            if item.get(k):
                                out.append(str(item[k]))
                                break
        else:
            with open(path, encoding='utf-8') as f:
                for line in f:
                    s = line.strip()
                    if s:
                        out.append(s)
    return out


def build_leak_check(
    val_texts: Iterable[str] = (),
    *,
    include_freya: bool = True,
    include_antalia: bool = True,
    include_held_out: bool = True,
    freya_texts: Optional[Iterable[str]] = None,
    antalia_texts: Optional[Iterable[str]] = None,
    cache_dir: Optional[str] = None,
    allow_offline_fallback: bool = False,
) -> LeakCheckV2:
    """Build LeakCheckV2 loaded with Freya-TR-Eval + Antalia-eval + me_read/val HELD_OUT + val_texts.

    Args:
        val_texts: Additional held-out / validation texts (e.g. extra me_read/val readings).
        include_freya: Include `freyavoice/freya-tr-eval`.
        include_antalia: Include `cloud0day3/antalia-eval` (120 prompts).
        include_held_out: Include `me_read/val` (`HELD_OUT` from `exp/codec_vs_mel_ceiling.py`), True by default.
        freya_texts: Optional pre-loaded Freya texts (bypasses network/cache for offline use).
        antalia_texts: Optional pre-loaded Antalia-eval texts (bypasses network/cache for offline use).
        cache_dir: Directory for local JSONL benchmark caches.
        allow_offline_fallback: If False (default), raise RuntimeError if a required benchmark
            cannot be loaded from cache or Hub. If True, warn and continue with available texts.
    """
    named: Dict[str, List[str]] = {}

    if include_freya:
        if freya_texts is not None:
            named['freya'] = list(freya_texts)
        else:
            try:
                named['freya'] = load_freya_eval(cache_dir=cache_dir)
            except Exception as e:
                if not allow_offline_fallback:
                    raise RuntimeError(
                        f'Failed to load {FREYA_EVAL_REPO} (pass cache_dir or allow_offline_fallback=True): {e}'
                    ) from e
                warnings.warn(f'Offline fallback: could not load {FREYA_EVAL_REPO}: {e}', RuntimeWarning)
                named['freya'] = []

    if include_antalia:
        if antalia_texts is not None:
            named['antalia'] = list(antalia_texts)
        else:
            try:
                named['antalia'] = load_antalia_eval(cache_dir=cache_dir)
            except Exception as e:
                if not allow_offline_fallback:
                    raise RuntimeError(
                        f'Failed to load {ANTALIA_EVAL_REPO} (pass cache_dir or allow_offline_fallback=True): {e}'
                    ) from e
                warnings.warn(f'Offline fallback: could not load {ANTALIA_EVAL_REPO}: {e}', RuntimeWarning)
                named['antalia'] = []

    if include_held_out:
        named['held_out'] = load_held_out_eval()

    vals = list(val_texts)
    if vals:
        named['val'] = vals

    return LeakCheckV2(named_sets=named)


# ---------------------------------------------------------------------------
# Mandatory TTS-Contamination Detector (cloud0day3/tts-contamination-detector)
# ---------------------------------------------------------------------------
class TTSContaminationDetector:
    """Wrapper for `cloud0day3/tts-contamination-detector` (drops AI-TTS in YODAS).

    Pass `scorer=callable(wav, sr) -> float` for deterministic offline testing.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        *,
        scorer: Optional[Callable[[np.ndarray, int], float]] = None,
        model_id: str = TTS_DETECTOR_REPO,
        device: Optional[str] = None,
    ) -> None:
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f'threshold must be in [0, 1], got {threshold}')
        self.threshold = float(threshold)
        self.model_id = model_id
        self.device = device
        self._scorer = scorer
        self._fe = None
        self._model = None
        self._spero_det = None
        self._tts_label_idx: int = 1

    def _ensure_loaded(self) -> None:
        if self._scorer is not None or self._model is not None or self._spero_det is not None:
            return
        import torch

        dev = self.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = dev

        # Official `cloud0day3/tts-contamination-detector` ships `detector.py` + `model.safetensors`
        # (frozen HuBERT-Large + linear head, no HuggingFace `preprocessor_config.json`).
        det_path = None
        try:
            from huggingface_hub import hf_hub_download
            det_path = hf_hub_download(self.model_id, 'detector.py', repo_type='model')
        except Exception:
            det_path = None
        if det_path is not None:
            import importlib.util
            import sys as _sys

            spec = importlib.util.spec_from_file_location('_spero_tts_detector', det_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                _sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
                if hasattr(mod, 'TTSDetector'):
                    self._spero_det = mod.TTSDetector.from_pretrained(self.model_id, device=dev)
                    return

        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self._fe = AutoFeatureExtractor.from_pretrained(self.model_id)
        self._model = AutoModelForAudioClassification.from_pretrained(self.model_id).to(dev).eval()

        id2label = getattr(self._model.config, 'id2label', {}) or {}
        for idx, name in id2label.items():
            low = str(name).lower()
            if any(k in low for k in ('tts', 'synth', 'fake', 'ai', 'spoof', 'contaminated')):
                self._tts_label_idx = int(idx)
                break

    def score(self, wav: np.ndarray, sr: int = SR) -> float:
        """Return probability in [0, 1] that `wav` is AI-generated TTS."""
        x = np.asarray(wav, dtype=np.float32)
        if x.ndim != 1 or len(x) == 0:
            raise ValueError('wav must be a non-empty 1-D float array')
        if self._scorer is not None:
            return float(np.clip(self._scorer(x, sr), 0.0, 1.0))

        self._ensure_loaded()
        if self._spero_det is not None:
            logits = self._spero_det.score_audio([(x, int(sr))])
            val = float(logits[0])
            if not math.isfinite(val):
                return 0.0
            prob = float(self._spero_det.probability(logits)[0])
            return float(np.clip(prob, 0.0, 1.0))

        import torch
        x16 = resample_audio(x, sr, 16000)
        inputs = self._fe(x16, sampling_rate=16000, return_tensors='pt')
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self._model(**inputs).logits[0]
            probs = torch.softmax(logits.float(), dim=-1)
            return float(probs[self._tts_label_idx].item())

    def is_contaminated(self, wav: np.ndarray, sr: int = SR) -> bool:
        return self.score(wav, sr) >= self.threshold

    def check(self, wav: np.ndarray, sr: int = SR) -> Tuple[bool, float]:
        """Return (is_clean, tts_prob)."""
        prob = self.score(wav, sr)
        return (prob < self.threshold), prob


# ---------------------------------------------------------------------------
# Naturalness-preserving audio preprocessing & acoustic metadata
# ---------------------------------------------------------------------------
def resample_audio(x: np.ndarray, sr: int, to_sr: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1).astype(np.float32)
    if sr == to_sr:
        return arr
    g = math.gcd(int(sr), int(to_sr))
    return resample_poly(arr, int(to_sr) // g, int(sr) // g).astype(np.float32)


def decode_audio_bytes(data: bytes) -> Tuple[np.ndarray, int]:
    import soundfile as sf
    x, sr = sf.read(io.BytesIO(data), dtype='float32', always_2d=True)
    return x.mean(axis=1).astype(np.float32), int(sr)


def level_audio(x: np.ndarray, target_dbfs: float = TARGET_DBFS) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    rms = float(np.sqrt((arr.astype(np.float64) ** 2).mean())) + 1e-9
    gain = min(10.0 ** (target_dbfs / 20.0) / rms, 0.99 / (float(np.abs(arr).max()) + 1e-9))
    return (arr * gain).astype(np.float32)


def _bool_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    if len(mask) == 0:
        return []
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def _frame_db(x: np.ndarray, sr: int, hop_ms: float = 10.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute per-10ms frame energy in dB, local noise floor, and speech activity mask."""
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    n = len(x) // hop
    if n == 0:
        return np.empty(0, np.float64), np.empty(0, np.float64), np.empty(0, bool), hop
    frames = x[:n * hop].reshape(n, hop).astype(np.float64)
    db = 10.0 * np.log10((frames ** 2).mean(axis=1) + 1e-10)
    block = 6000  # 60s blocks at 10ms hop
    floor = np.concatenate([
        np.full(len(db[i:i + block]), np.percentile(db[i:i + block], 10))
        for i in range(0, n, block)
    ])
    sp = (db > floor + 12.0) & (db > -55.0)
    return db, floor, sp, hop


def trim_edges_natural(
    x: np.ndarray,
    sr: int,
    pad_ms: float = 80.0,
    min_speech_ms: float = 80.0,
) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
    """Edge-only silence trim keeping `pad_ms` (default 80 ms) of natural onset/offset breath.

    Internal pauses between speech onset and offset are NEVER trimmed or shortened.
    Returns (trimmed_wav_or_None, trim_info).
    """
    arr = np.asarray(x, dtype=np.float32)
    db, _, sp, hop = _frame_db(arr, sr, hop_ms=10.0)
    if len(sp) == 0:
        return None, {'lead_trimmed_s': 0.0, 'trail_trimmed_s': 0.0}

    # Filter isolated short clicks ONLY when locating first/last real speech frame
    min_frames = max(1, int(round(min_speech_ms / 10.0)))
    sp_clean = sp.copy()
    for s, e in _bool_runs(sp_clean):
        if e - s < min_frames:
            sp_clean[s:e] = False

    runs = _bool_runs(sp_clean)
    if not runs:
        return None, {'lead_trimmed_s': 0.0, 'trail_trimmed_s': 0.0}

    pad_samples = int(round(sr * pad_ms / 1000.0))
    start_sample = max(0, runs[0][0] * hop - pad_samples)
    end_sample = min(len(arr), runs[-1][1] * hop + pad_samples)
    trimmed = arr[start_sample:end_sample]
    info = {
        'lead_trimmed_s': round(start_sample / sr, 4),
        'trail_trimmed_s': round((len(arr) - end_sample) / sr, 4),
    }
    return trimmed, info


def estimate_bandwidth_hz(x: np.ndarray, sr: int, rolloff_db: float = -35.0, band_hz: float = 250.0) -> float:
    """Estimate effective upper spectral frequency (Hz) of speech energy.

    Integrates active-speech power into `band_hz` subbands and finds the highest
    subband whose power stays within `rolloff_db` of the peak core speech subband
    (300-3400 Hz). Robust to broadband room/mic noise floor. Returns [0.0, sr / 2].
    """
    arr = np.asarray(x, dtype=np.float32)
    n_fft = min(2048, max(256, 1 << int(math.floor(math.log2(max(256, len(arr)))))))
    if len(arr) < n_fft:
        arr = np.pad(arr, (0, n_fft - len(arr)))
    hop = n_fft // 2
    n_frames = 1 + (len(arr) - n_fft) // hop
    win = np.hanning(n_fft).astype(np.float32)

    frames = np.lib.stride_tricks.as_strided(
        arr,
        shape=(n_frames, n_fft),
        strides=(arr.strides[0] * hop, arr.strides[0]),
    )
    frame_energy = (frames ** 2).mean(axis=1)
    max_e = float(frame_energy.max()) if len(frame_energy) else 0.0
    if max_e <= 1e-10:
        return 0.0
    active = frames[frame_energy >= 0.05 * max_e]
    if len(active) == 0:
        active = frames

    spec = np.abs(np.fft.rfft(active * win[None, :], axis=1)) ** 2
    mean_pow = spec.mean(axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    nyq = sr / 2.0
    edges = np.arange(0.0, nyq + band_hz, band_hz)
    band_centers = []
    band_db = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (freqs >= lo) & (freqs < hi)
        if not np.any(mask):
            continue
        band_centers.append(min(nyq, float(hi)))
        band_db.append(10.0 * math.log10(float(mean_pow[mask].sum()) + 1e-15))

    if not band_db:
        return 0.0
    centers = np.asarray(band_centers, dtype=np.float64)
    bdb = np.asarray(band_db, dtype=np.float64)

    speech_band = (centers >= 300.0) & (centers <= min(3400.0, nyq))
    if not np.any(speech_band):
        return 0.0
    ref_db = float(bdb[speech_band].max())
    above = np.where(bdb >= ref_db + rolloff_db)[0]
    if len(above) == 0:
        return 0.0
    return float(centers[int(above[-1])])


def estimate_f0_hz(x: np.ndarray, sr: int) -> Optional[float]:
    """Median fundamental frequency (Hz) via normalized autocorrelation at 8 kHz."""
    y = resample_audio(x, sr, 8000)
    win, hop = 320, 160
    if len(y) < win * 2:
        return None
    f = np.stack([y[i:i + win] for i in range(0, len(y) - win, hop)])
    f = f - f.mean(axis=1, keepdims=True)
    f = f[(f ** 2).mean(axis=1) > 0.1 * (y ** 2).mean()]
    if len(f) < 6:
        return None
    ac = np.fft.irfft(np.abs(np.fft.rfft(f, 1024)) ** 2)[:, :win]
    ac = ac / (ac[:, :1] + 1e-12) / (1.0 - np.arange(win) / win)
    lo, hi = 8000 // 350, 8000 // 70
    seg = ac[:, lo:hi]
    best = seg.max(axis=1)
    k = np.argmax(seg >= 0.9 * best[:, None], axis=1)
    for i in range(len(k)):
        while k[i] + 1 < seg.shape[1] and seg[i, k[i] + 1] > seg[i, k[i]]:
            k[i] += 1
    ok = best > 0.5
    return float(np.median(8000.0 / (k[ok] + lo))) if ok.sum() >= 6 else None


def measure_naturalness(x: np.ndarray, sr: int, text: str) -> Dict[str, Any]:
    """Compute per-clip naturalness & acoustic metadata matching exp/naturalness.py conventions.

    Returns dict with:
        pause_count, pause_s, max_pause_s, chars_per_s, snr_db, bw_hz, f0_med_hz, dur_s, active_dur_s
    """
    arr = np.asarray(x, dtype=np.float32)
    dur_s = len(arr) / float(sr) if sr > 0 else 0.0
    hop = max(1, int(round(sr * 0.01)))  # 10 ms frames
    win = max(hop, int(round(sr * 0.0427)))  # ~42.7 ms window (1024 @ 24kHz)

    # Frame RMS for internal pause detection (matching exp/naturalness.py pace())
    n_frames = max(1, 1 + max(0, len(arr) - win) // hop)
    padded = np.pad(arr, (0, max(0, (n_frames - 1) * hop + win - len(arr))))
    rms = np.array([
        math.sqrt(float(np.mean(padded[i * hop:i * hop + win].astype(np.float64) ** 2)) + 1e-12)
        for i in range(n_frames)
    ], dtype=np.float64)

    rms_max = float(rms.max()) if len(rms) else 0.0
    on = np.where(rms > 0.1 * rms_max)[0] if rms_max > 1e-5 else np.empty(0, dtype=np.int64)
    if len(on) == 0:
        return {
            'pause_count': 0,
            'pause_s': 0.0,
            'max_pause_s': 0.0,
            'chars_per_s': 0.0,
            'snr_db': 0.0,
            'bw_hz': 0.0,
            'f0_med_hz': None,
            'dur_s': round(dur_s, 3),
            'active_dur_s': 0.0,
        }

    core_low = rms[on[0]:on[-1] + 1] < 0.1 * rms_max
    pause_runs = [e - s for s, e in _bool_runs(core_low) if (e - s) * 0.01 >= 0.15]
    pause_s = float(sum(pause_runs) * 0.01)
    max_pause_s = float(max(pause_runs) * 0.01) if pause_runs else 0.0
    active_dur_s = float((on[-1] - on[0] + 1) * 0.01)

    n_chars = len(norm_text(text))
    cps = (n_chars / active_dur_s) if active_dur_s > 0 else 0.0

    # SNR: 60th percentile of speech frames minus 5th percentile of all frames (pipeline/core.py)
    db, _, sp, _ = _frame_db(arr, sr, hop_ms=10.0)
    snr = float(np.percentile(db[sp], 60) - np.percentile(db, 5)) if (len(db) and sp.any()) else 0.0

    bw_hz = estimate_bandwidth_hz(arr, sr)
    f0 = estimate_f0_hz(arr, sr)

    return {
        'pause_count': len(pause_runs),
        'pause_s': round(pause_s, 3),
        'max_pause_s': round(max_pause_s, 3),
        'chars_per_s': round(cps, 2),
        'snr_db': round(snr, 2),
        'bw_hz': round(bw_hz, 1),
        'f0_med_hz': round(f0, 1) if f0 is not None else None,
        'dur_s': round(dur_s, 3),
        'active_dur_s': round(active_dur_s, 3),
    }


# ---------------------------------------------------------------------------
# Style / acoustic / emotion tag extraction
# ---------------------------------------------------------------------------
_EMOTION_MAP: Dict[str, str] = {
    'neutral': 'neutral', 'nötr': 'neutral', 'natural': 'neutral',
    'happy': 'happy', 'mutlu': 'happy', 'joy': 'happy', 'sevinç': 'happy',
    'sad': 'sad', 'üzgün': 'sad', 'sadness': 'sad',
    'angry': 'angry', 'kızgın': 'angry', 'öfkeli': 'angry', 'anger': 'angry',
    'fear': 'fear', 'fearful': 'fear', 'korku': 'fear', 'korkmuş': 'fear',
    'disgust': 'disgust', 'iğrenme': 'disgust',
    'surprise': 'surprise', 'surprised': 'surprise', 'şaşkın': 'surprise',
    'calm': 'calm', 'sakin': 'calm',
}

_STYLE_MAP: Dict[str, str] = {
    'normal': 'normal', 'regular': 'normal', 'default': 'normal',
    'whisper': 'whisper', 'whispering': 'whisper', 'fısıltı': 'whisper',
    'laughter': 'laughter', 'laugh': 'laughter', 'laughing': 'laughter', 'gülme': 'laughter', 'kahkaha': 'laughter',
    'sigh': 'sigh', 'sighing': 'sigh', 'iç çekme': 'sigh',
}


def extract_style_tags(
    meta: Optional[Dict[str, Any]] = None,
    acoustics: Optional[Dict[str, Any]] = None,
    *,
    source: Optional[str] = None,
) -> List[str]:
    """Extract canonical acoustic & expressive style tags for conditioning.

    Emits:
      - Environment: `<studio>` or `<wild>`
      - Pace bucket: `<pace_slow>`, `<pace_normal>`, `<pace_fast>`
      - Pause bucket: `<pause_none>`, `<pause_natural>`, `<pause_rich>`
      - Pitch bucket: `<pitch_low>`, `<pitch_mid>`, `<pitch_high>`
      - Optional emotion/style tags (e.g. from `emotional_tr`): `<emo_happy>`, `<style_whisper>`, etc.
    """
    meta = meta or {}
    acoustics = acoustics or {}
    tags: List[str] = []

    # 1. Studio vs wild
    env_raw = tr_lower(str(meta.get('environment') or meta.get('acoustics') or meta.get('recording_env') or ''))
    reverb_raw = tr_lower(str(meta.get('reverberation') or ''))
    is_studio_src = bool(source and SOURCES.get(source, {}).get('studio', False))
    if meta.get('is_studio') is True or is_studio_src or any(k in env_raw for k in ('studio', 'close', 'clean', 'anechoic')):
        tags.append('<studio>')
    elif any(k in env_raw for k in ('wild', 'noisy', 'outdoor', 'room', 'echo')) or 'very reverberant' in reverb_raw:
        tags.append('<wild>')
    else:
        snr = float(acoustics.get('snr_db', 0.0) or 0.0)
        bw = float(meta.get('bandwidth') or acoustics.get('bw_hz') or 0.0)
        tags.append('<studio>' if (snr >= 25.0 and bw >= 14000.0) else '<wild>')

    # 2. Pace bucket (calibrated to Turkish naturalness: Alperen ~17.7 chars/s)
    rate_raw = tr_lower(str(meta.get('speaking_rate') or meta.get('pace') or ''))
    cps = acoustics.get('chars_per_s')
    if cps is not None and cps > 0:
        if cps < 14.0:
            tags.append('<pace_slow>')
        elif cps <= 19.5:
            tags.append('<pace_normal>')
        else:
            tags.append('<pace_fast>')
    elif 'slow' in rate_raw:
        tags.append('<pace_slow>')
    elif 'fast' in rate_raw or 'rapid' in rate_raw:
        tags.append('<pace_fast>')
    elif rate_raw:
        tags.append('<pace_normal>')

    # 3. Pause bucket
    p_cnt = acoustics.get('pause_count')
    p_s = float(acoustics.get('pause_s', 0.0) or 0.0)
    if p_cnt is not None:
        if p_cnt == 0:
            tags.append('<pause_none>')
        elif p_cnt >= 3 or p_s > 1.2:
            tags.append('<pause_rich>')
        else:
            tags.append('<pause_natural>')

    # 4. Pitch bucket
    f0 = acoustics.get('f0_med_hz')
    pitch_raw = tr_lower(str(meta.get('pitch') or meta.get('pitch_level') or ''))
    if f0 is not None and f0 > 0:
        if f0 < 130.0:
            tags.append('<pitch_low>')
        elif f0 <= 200.0:
            tags.append('<pitch_mid>')
        else:
            tags.append('<pitch_high>')
    elif 'low' in pitch_raw:
        tags.append('<pitch_low>')
    elif 'high' in pitch_raw:
        tags.append('<pitch_high>')
    elif pitch_raw:
        tags.append('<pitch_mid>')

    # 5. Emotion & speaking style tags (e.g. atasoglu/turkish-emotional-speech-100h)
    emo = meta.get('emotion')
    if emo:
        e_norm = _EMOTION_MAP.get(tr_lower(str(emo)).strip(), re.sub(r'[^a-z0-9_]+', '_', tr_lower(str(emo)).strip()))
        if e_norm:
            tags.append(f'<emo_{e_norm}>')

    sty = meta.get('style')
    if sty:
        s_norm = _STYLE_MAP.get(tr_lower(str(sty)).strip(), re.sub(r'[^a-z0-9_]+', '_', tr_lower(str(sty)).strip()))
        if s_norm:
            tags.append(f'<style_{s_norm}>')

    return tags


# ---------------------------------------------------------------------------
# Open-licensed source iterators (streaming HF + offline injectable rows)
# ---------------------------------------------------------------------------
def _extract_audio_field(val: Any, default_sr: int) -> Tuple[Union[np.ndarray, bytes], int]:
    """Normalize HF dataset audio field (dict with array/bytes, bytes, or ndarray)."""
    if isinstance(val, dict):
        if val.get('array') is not None:
            return np.asarray(val['array'], dtype=np.float32), int(val.get('sampling_rate') or default_sr)
        if val.get('bytes') is not None:
            return val['bytes'], int(val.get('sampling_rate') or default_sr)
        if val.get('path'):
            import soundfile as sf
            x, sr = sf.read(val['path'], dtype='float32', always_2d=True)
            return x.mean(axis=1).astype(np.float32), int(sr)
    if isinstance(val, (bytes, bytearray)):
        return bytes(val), default_sr
    return np.asarray(val, dtype=np.float32), default_sr


def _is_clean_caption_noise(row: Dict[str, Any], allowed_noise: Sequence[str], min_snr_meta: Optional[float]) -> bool:
    noise = tr_lower(str(row.get('noise') or row.get('noise_level') or row.get('noisiness') or ''))
    if noise:
        if any(bad in noise for bad in ('very noisy', 'noisy', 'heavy noise', 'music', 'background music')):
            if not any(ok == noise for ok in allowed_noise):
                return False
    snr_val = row.get('snr') or row.get('snr_db') or row.get('c50')
    if min_snr_meta is not None and snr_val is not None:
        try:
            if float(snr_val) < min_snr_meta:
                return False
        except (TypeError, ValueError):
            pass
    return True


def _build_alania_caption_clip(utt_id: str, row: Dict[str, Any], audio: Union[np.ndarray, bytes], sr: int) -> RawClip:
    text = str(row.get('text_spoken') or row.get('text') or row.get('transcript') or '').strip()
    meta = {
        k: row[k]
        for k in (
            'bandwidth', 'bw_hz', 'noise', 'noise_level', 'reverberation',
            'environment', 'acoustics', 'speaking_rate', 'pace', 'pitch',
            'pitch_level', 'gender', 'caption', 'snr', 'snr_db',
        )
        if k in row and row[k] is not None
    }
    return RawClip(
        key=f'alania_captions:{utt_id}',
        audio=audio,
        sr=sr,
        text=text,
        source='alania_captions',
        licence=str(row.get('license') or row.get('licence') or SOURCES['alania_captions']['licence']),
        kind='real',
        speaker=MALE if row.get('gender') == 'male' else FEMALE if row.get('gender') == 'female' else None,
        meta=meta,
    )


def _stream_yodas3_tr(configs: Sequence[str] = ('tr000', 'tr100'), split: str = 'train') -> Iterator[Dict[str, Any]]:
    """Lazily stream Turkish audio rows from `espnet/yodas3`."""
    from datasets import load_dataset
    repo = SOURCES['alania_captions']['audio_repo']
    loaded_any = False
    last_err: Optional[Exception] = None
    for cfg in configs:
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True)
            loaded_any = True
            yield from ds
        except Exception as e:
            last_err = e
    if not loaded_any:
        try:
            yield from load_dataset(repo, split=split, streaming=True)
        except Exception as e:
            raise RuntimeError(f'Failed to stream {repo} ({configs}): {last_err or e}') from e


def iter_alania_captions(
    *,
    captions_rows: Optional[Iterable[Dict[str, Any]]] = None,
    yodas_rows: Optional[Iterable[Dict[str, Any]]] = None,
    audio_lookup: Optional[Callable[[str, Dict[str, Any]], Optional[Tuple[Union[np.ndarray, bytes], int]]]] = None,
    yodas_configs: Sequence[str] = ('tr000', 'tr100'),
    yodas3_tier: str = 'clean',
    yodas3_cache_dir: Optional[str] = None,
    done_keys: Optional[set[str]] = None,
    min_bw_hz: float = 16000.0,
    min_snr_meta: Optional[float] = None,
    allowed_noise: Sequence[str] = ('very clean', 'clean', 'almost no noise', 'low', 'slightly noisy'),
    limit: Optional[int] = None,
) -> Iterator[RawClip]:
    """Stream `cloud0day3/alania-speech-captions-tr` joined with `espnet/yodas3.1`.

    Filters `bandwidth >= min_bw_hz` (default 16000 Hz) and clean/low-noise captions,
    carrying caption metadata for `<studio>`/`<wild>`, pace, pause, and pitch tags.

    Audio resolution order:
      1. In live CLI mode (`captions_rows is None` and `yodas_rows is None` and `audio_lookup is None`),
         delegates to `pipeline.yodas3` using the shipped `pipeline/data/yodas3_tr_index.json.gz`
         byte-offset tar map (fetches only needed HTTP byte ranges from `espnet/yodas3.1`).
      2. If `audio_lookup` is provided, calls `audio_lookup(utt_id, row)`.
      3. Else if a caption row already contains `'audio'`, uses it directly.
      4. Else indexes filtered captions by `utt_id`/`audio_id`/`id` and joins them
         lazily against `yodas_rows` (or streamed `espnet/yodas3.1` Turkish shards).
    """
    if captions_rows is None and yodas_rows is None and audio_lookup is None:
        from pipeline import yodas3 as y3
        tbl = y3.captions(cache=yodas3_cache_dir)
        sel = y3.select(tbl, tier=yodas3_tier)
        if min_bw_hz > 0 and 'bandwidth_hz' in sel.columns:
            sel = sel[sel['bandwidth_hz'] >= min_bw_hz]
        if min_snr_meta is not None and 'snr_estimate_db' in sel.columns:
            sel = sel[sel['snr_estimate_db'] >= min_snr_meta]
        # Map done keys from alania_captions:<id> to yodas3:<id> so resume skips already-fetched recordings
        y3_done = frozenset(
            k.replace('alania_captions:', 'yodas3:', 1) if k.startswith('alania_captions:') else k
            for k in (done_keys or ())
        )
        bw_by_seg = (
            dict(zip(sel['segment_id'].astype(str), sel['bandwidth_hz'].astype(float)))
            if 'segment_id' in sel.columns and 'bandwidth_hz' in sel.columns
            else {}
        )
        folder = yodas3_cache_dir or os.path.join('/tmp', 'yodas3_index_cache')
        yielded = 0
        for key, seg, text, tag, extra in y3.pairs(sel, folder, done=y3_done):
            if limit is not None and yielded >= limit:
                return
            utt_id = key.split(':', 1)[1] if ':' in key else key
            meta = dict(extra or {})
            meta.setdefault('environment', 'wild')
            meta.setdefault('bw_hz', bw_by_seg.get(utt_id, max(float(min_bw_hz), 15000.0)))
            yield RawClip(
                key=f'alania_captions:{utt_id}',
                audio=np.asarray(seg, dtype=np.float32),
                sr=SR,
                text=str(text or '').strip(),
                source='alania_captions',
                licence=SOURCES['alania_captions']['licence'],
                kind='real',
                speaker=tag,
                meta=meta,
            )
            yielded += 1
        return

    if captions_rows is None:
        from datasets import load_dataset
        captions_rows = load_dataset(SOURCES['alania_captions']['repo'], split='train', streaming=True)

    yielded = 0
    pending_by_id: Dict[str, Tuple[str, Dict[str, Any]]] = {}

    for idx, row in enumerate(captions_rows):
        if limit is not None and yielded >= limit:
            return
        bw = row.get('bandwidth') or row.get('bw_hz') or row.get('effective_bandwidth')
        if bw is not None and float(bw) < min_bw_hz:
            continue
        if not _is_clean_caption_noise(row, allowed_noise, min_snr_meta):
            continue

        utt_id = str(row.get('utt_id') or row.get('audio_id') or row.get('id') or idx)
        text = str(row.get('text_spoken') or row.get('text') or row.get('transcript') or '').strip()
        if not text:
            continue

        if audio_lookup is not None:
            resolved = audio_lookup(utt_id, row)
            if resolved is None:
                continue
            audio, sr = resolved
            yield _build_alania_caption_clip(utt_id, row, audio, sr)
            yielded += 1
        elif row.get('audio') is not None:
            audio, sr = _extract_audio_field(row['audio'], 16000)
            yield _build_alania_caption_clip(utt_id, row, audio, sr)
            yielded += 1
        else:
            # Captions-only metadata row: stage for lazy join against espnet/yodas3
            pending_by_id[utt_id] = (utt_id, row)
            # Also index alternative id key if distinct (e.g. utt_id vs audio_id)
            alt_id = row.get('audio_id') or row.get('id')
            if alt_id and str(alt_id) != utt_id:
                pending_by_id.setdefault(str(alt_id), (utt_id, row))

    if not pending_by_id or (limit is not None and yielded >= limit):
        return

    y_stream = _stream_yodas3_tr(configs=yodas_configs) if yodas_rows is None else yodas_rows
    matched_utts: set[str] = set()
    for y_row in y_stream:
        if (limit is not None and yielded >= limit) or not pending_by_id:
            break
        if y_row.get('audio') is None:
            continue
        cand_ids = [
            str(y_row[k]) for k in ('utt_id', 'audio_id', 'id')
            if y_row.get(k) is not None
        ]
        hit = None
        for cid in cand_ids:
            if cid in pending_by_id:
                hit = pending_by_id.pop(cid)
                break
        if hit is None:
            continue
        utt_id, cap_row = hit
        if utt_id in matched_utts:
            continue
        matched_utts.add(utt_id)
        # Remove any alias key pointing to the same caption row
        for k in ('utt_id', 'audio_id', 'id'):
            alias = cap_row.get(k)
            if alias is not None:
                pending_by_id.pop(str(alias), None)
        audio, sr = _extract_audio_field(y_row['audio'], 16000)
        yield _build_alania_caption_clip(utt_id, cap_row, audio, sr)
        yielded += 1


def iter_freya_yodas(
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    split: str = 'train',
    limit: Optional[int] = None,
) -> Iterator[RawClip]:
    """Stream `freyavoice/yz50-yodas-tr-1000h` (497h Freya re-transcribed YODAS-TR via pyarrow)."""
    if rows is None:
        import pyarrow.parquet as pq
        from pipeline.scrape import hf_files

        def _stream() -> Iterator[Dict[str, Any]]:
            for fname, path in hf_files(SOURCES['freya_yodas']['repo'], 'data/labeled/train-*.parquet'):
                pf = pq.ParquetFile(path)
                for j, b in enumerate(pf.iter_batches(64)):
                    for k, r in enumerate(b.to_pylist()):
                        r.setdefault('id', f'{os.path.basename(fname)}:{j}:{k}')
                        yield r
        rows = _stream()
    yielded = 0
    for idx, row in enumerate(rows):
        if limit is not None and yielded >= limit:
            break
        text = str(row.get('text') or row.get('text_spoken') or row.get('transcript') or '').strip()
        if not text or row.get('audio') is None:
            continue
        audio, sr = _extract_audio_field(row['audio'], 24000)
        uid = str(row.get('id') or row.get('utt_id') or idx)
        yield RawClip(
            key=f'freya_yodas:{uid}',
            audio=audio,
            sr=sr,
            text=text,
            source='freya_yodas',
            licence=str(row.get('license') or row.get('licence') or SOURCES['freya_yodas']['licence']),
            kind='real',
            speaker=MALE if row.get('gender') == 'male' else FEMALE if row.get('gender') == 'female' else None,
            meta={k: v for k, v in row.items() if k not in ('audio', 'text', 'text_spoken')},
        )
        yielded += 1


def iter_antalia_voice(
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    limit: Optional[int] = None,
) -> Iterator[RawClip]:
    """Stream `cloud0day3/antalia-voice-corpus` (5h studio natural-pause speech)."""
    if rows is None:
        from huggingface_hub import HfApi, snapshot_download

        repo = SOURCES['antalia_voice']['repo']
        files = sorted(HfApi().list_repo_files(repo, repo_type='dataset'))
        shards = [
            f for f in files
            if f.endswith('.parquet')
            and not re.search(r'(^|[/_-])(test|eval|validation|val|dev)([/_.-]|$)', f.lower())
        ]
        if shards:
            import pyarrow.parquet as pq
            from pipeline.scrape import hf_open

            def _stream() -> Iterator[Dict[str, Any]]:
                for fn in shards:
                    with hf_open(repo, fn) as h:
                        pf = pq.ParquetFile(h)
                        names = pf.schema_arrow.names
                        a_col = next((c for c in ('audio', 'wav', 'flac') if c in names), None)
                        t_col = next((c for c in ('text_spoken', 'text', 'transcript', 'sentence') if c in names), None)
                        if not a_col or not t_col:
                            raise RuntimeError(f'{repo}/{fn}: missing audio/text columns in {names}')
                        for i, b in enumerate(pf.iter_batches(64, columns=[a_col, t_col])):
                            for j, r in enumerate(b.to_pylist()):
                                yield {'id': f'{fn}:{i}:{j}', 'audio': r[a_col], 'text': r[t_col]}
            rows = _stream()
        elif 'metadata.jsonl' in files:
            def _stream_wavs() -> Iterator[Dict[str, Any]]:
                root = snapshot_download(repo, repo_type='dataset')
                meta_path = os.path.join(root, 'metadata.jsonl')
                with open(meta_path, 'r', encoding='utf-8') as f:
                    for idx, line in enumerate(f):
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        if r.get('audio_qa_status') and r.get('audio_qa_status') != 'passed':
                            continue
                        fn = r.get('file_name') or r.get('audio')
                        if not fn:
                            continue
                        wav_path = os.path.join(root, fn)
                        if not os.path.exists(wav_path):
                            continue
                        yield {
                            'id': str(r.get('clip_id') or idx),
                            'audio': {'path': wav_path, 'sampling_rate': int(r.get('sample_rate_hz') or 24000)},
                            'text': r.get('normalized_transcript') or r.get('transcript') or r.get('text') or '',
                            'category': r.get('campaign_category'),
                            'snr': r.get('estimated_snr_db'),
                        }
            rows = _stream_wavs()
        else:
            raise RuntimeError(f'{repo}: unsupported layout (no parquet or metadata.jsonl), files={files[:10]}')

    yielded = 0
    for idx, row in enumerate(rows):
        if limit is not None and yielded >= limit:
            break
        text = str(row.get('text_spoken') or row.get('text') or row.get('transcript') or '').strip()
        if not text or row.get('audio') is None:
            continue
        audio, sr = _extract_audio_field(row['audio'], 24000)
        uid = str(row.get('id') or idx)
        yield RawClip(
            key=f'antalia_voice:{uid}',
            audio=audio,
            sr=sr,
            text=text,
            source='antalia_voice',
            licence=str(row.get('license') or row.get('licence') or SOURCES['antalia_voice']['licence']),
            kind='real',
            meta={'is_studio': True, 'environment': 'studio'},
        )
        yielded += 1


def iter_emotional_tr(
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    split: str = 'train',
    limit: Optional[int] = None,
) -> Iterator[RawClip]:
    """Stream `atasoglu/turkish-emotional-speech-100h` (Apache-2.0, 48kHz, 8 emotions + 4 styles)."""
    if rows is None:
        import pyarrow.parquet as pq
        from pipeline.scrape import hf_files

        def _stream() -> Iterator[Dict[str, Any]]:
            for fname, path in hf_files(SOURCES['emotional_tr']['repo'], 'data/*.parquet'):
                pf = pq.ParquetFile(path)
                for j, b in enumerate(pf.iter_batches(64)):
                    for k, r in enumerate(b.to_pylist()):
                        r.setdefault('id', f'{os.path.basename(fname)}:{j}:{k}')
                        yield r
        rows = _stream()
    yielded = 0
    for idx, row in enumerate(rows):
        if limit is not None and yielded >= limit:
            break
        text = str(row.get('text') or row.get('transcript') or row.get('sentence') or '').strip()
        if not text or row.get('audio') is None:
            continue
        audio, sr = _extract_audio_field(row['audio'], 48000)
        uid = str(row.get('id') or row.get('utterance_id') or idx)
        meta: Dict[str, Any] = {'is_studio': True, 'environment': 'studio'}
        if row.get('emotion'):
            meta['emotion'] = row['emotion']
        if row.get('style') or row.get('speaking_style'):
            meta['style'] = row.get('style') or row.get('speaking_style')
        if row.get('speaker_id') is not None:
            meta['speaker_id'] = row['speaker_id']
        yield RawClip(
            key=f'emotional_tr:{uid}',
            audio=audio,
            sr=sr,
            text=text,
            source='emotional_tr',
            licence=str(row.get('license') or row.get('licence') or SOURCES['emotional_tr']['licence']),
            kind='real',
            speaker=MALE if row.get('gender') == 'male' else FEMALE if row.get('gender') == 'female' else None,
            meta=meta,
        )
        yielded += 1


def iter_tsc_clean(
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    split: str = 'train',
    limit: Optional[int] = None,
) -> Iterator[RawClip]:
    """Stream `KaanAydinli/tsc-tr-filtered-94h-clean` (MIT 94h clean TSC via pyarrow)."""
    if rows is None:
        import pyarrow.parquet as pq
        from pipeline.scrape import hf_files

        def _stream() -> Iterator[Dict[str, Any]]:
            for fname, path in hf_files(SOURCES['tsc_clean']['repo'], 'data/train-*.parquet'):
                pf = pq.ParquetFile(path)
                for j, b in enumerate(pf.iter_batches(64)):
                    for k, r in enumerate(b.to_pylist()):
                        r.setdefault('id', f'{os.path.basename(fname)}:{j}:{k}')
                        yield r
        rows = _stream()
    yielded = 0
    for idx, row in enumerate(rows):
        if limit is not None and yielded >= limit:
            break
        text = str(row.get('text') or row.get('transcript') or row.get('sentence') or '').strip()
        if not text or row.get('audio') is None:
            continue
        audio, sr = _extract_audio_field(row['audio'], 16000)
        uid = str(row.get('id') or idx)
        yield RawClip(
            key=f'tsc_clean:{uid}',
            audio=audio,
            sr=sr,
            text=text,
            source='tsc_clean',
            licence=str(row.get('license') or row.get('licence') or SOURCES['tsc_clean']['licence']),
            kind='real',
            speaker=MALE if row.get('gender') == 'male' else FEMALE if row.get('gender') == 'female' else None,
            meta={k: v for k, v in row.items() if k not in ('audio', 'text')},
        )
        yielded += 1


def iter_alania_synth(
    shards: Sequence[int] = (0,),
    *,
    config: str = 'cc-by',
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    limit: Optional[int] = None,
) -> Iterator[RawClip]:
    """Stream `cloud0day3/alania-synthetic-speech-tr` (shard-selectable)."""
    if rows is None:
        from pipeline.scrape import alania_files
        import pyarrow.parquet as pq

        def _stream() -> Iterator[Dict[str, Any]]:
            for _, p in alania_files(list(shards), config=config):
                pf = pq.ParquetFile(p)
                cols = [c for c in ('id', 'audio', 'text_spoken', 'gender', 'voice_id', 'qc_utmos', 'license')
                        if c in pf.schema_arrow.names]
                for b in pf.iter_batches(256, columns=cols):
                    yield from b.to_pylist()
        rows = _stream()

    yielded = 0
    for idx, row in enumerate(rows):
        if limit is not None and yielded >= limit:
            break
        text = str(row.get('text_spoken') or row.get('text') or '').strip()
        if not text or row.get('audio') is None:
            continue
        audio, sr = _extract_audio_field(row['audio'], 24000)
        uid = str(row.get('id') or idx)
        yield RawClip(
            key=f'alania_synth:{uid}',
            audio=audio,
            sr=sr,
            text=text,
            source='alania_synth',
            licence=str(row.get('license') or row.get('licence') or SOURCES['alania_synth']['licence']),
            kind='synthetic',
            speaker=MALE if row.get('gender') == 'male' else FEMALE if row.get('gender') == 'female' else None,
            meta={
                'is_studio': True,
                'environment': 'studio',
                'voice_id': row.get('voice_id'),
                'utmos': row.get('qc_utmos'),
            },
        )
        yielded += 1


def iter_omnivoice_tr(
    *,
    rows: Optional[Iterable[Dict[str, Any]]] = None,
    split: str = 'train',
    strip_tags: bool = True,
    limit: Optional[int] = None,
) -> Iterator[RawClip]:
    """Stream `SynDataLab-EN/omnivoice-tr` (~61h CC-BY-4.0 conversational w/ hesitations & sighs)."""
    if rows is None:
        import pyarrow.parquet as pq
        from pipeline.scrape import hf_files

        def _stream() -> Iterator[Dict[str, Any]]:
            for fname, path in hf_files(SOURCES['omnivoice_tr']['repo'], 'data/*.parquet'):
                pf = pq.ParquetFile(path)
                for j, b in enumerate(pf.iter_batches(64)):
                    for k, r in enumerate(b.to_pylist()):
                        r.setdefault('id', f'{os.path.basename(fname)}:{j}:{k}')
                        yield r
        rows = _stream()
    yielded = 0
    for idx, row in enumerate(rows):
        if limit is not None and yielded >= limit:
            break
        raw_text = str(row.get('text') or row.get('text_spoken') or row.get('transcript') or '').strip()
        if not raw_text or row.get('audio') is None:
            continue
        bracket_tags = re.findall(r'\[([^\]]+)\]', raw_text)
        text = re.sub(r'\s*\[[^\]]+\]\s*', ' ', raw_text).strip() if strip_tags else raw_text
        if not text:
            continue
        audio, sr = _extract_audio_field(row['audio'], 24000)
        uid = str(row.get('id') or idx)
        meta: Dict[str, Any] = {'is_studio': True, 'environment': 'studio'}
        if bracket_tags:
            meta['style'] = bracket_tags[0].strip().lower()
            meta['raw_tags'] = bracket_tags
        yield RawClip(
            key=f'omnivoice_tr:{uid}',
            audio=audio,
            sr=sr,
            text=text,
            source='omnivoice_tr',
            licence=str(row.get('license') or row.get('licence') or SOURCES['omnivoice_tr']['licence']),
            kind='real',
            speaker=MALE if row.get('gender') == 'male' else FEMALE if row.get('gender') == 'female' else None,
            meta=meta,
        )
        yielded += 1


# ---------------------------------------------------------------------------
# Clip preprocessing pipeline
# ---------------------------------------------------------------------------
def _resolve_raw_audio(clip: RawClip) -> Tuple[np.ndarray, int]:
    if callable(clip.audio):
        wav, sr = clip.audio()
        return np.asarray(wav, dtype=np.float32), int(sr)
    if isinstance(clip.audio, (bytes, bytearray)):
        return decode_audio_bytes(bytes(clip.audio))
    return np.asarray(clip.audio, dtype=np.float32), int(clip.sr)


def preprocess_clip(
    clip: RawClip,
    cfg: PrepConfig,
    leak: LeakCheck,
    detector: Optional[TTSContaminationDetector] = None,
) -> Tuple[Optional[PreparedClip], Optional[Tuple[str, Dict[str, Any]]]]:
    """Run licence, text normalization, LeakCheck v2, edge-only natural trim,
    acoustic metrics, TTS-contamination filter, and style tag extraction on one clip.

    Returns:
        (PreparedClip, None) on pass, or (None, (reason, detail_dict)) on reject.
    """
    # 1. Open licence gate
    if not is_open_licence(clip.licence, allow_own=cfg.allow_own_licence):
        return None, ('unapproved_licence', {'licence': clip.licence, 'source': clip.source})

    # 2. Text normalization & basic checks
    raw_text = (clip.text or '').strip()
    if not raw_text:
        return None, ('empty_text', {})
    text = normalize_turkish(raw_text, preserve_punct=cfg.preserve_punct) if cfg.normalize_text else raw_text
    if not text or not encode_text(text):
        return None, ('empty_text', {'raw_text': raw_text})
    if len(norm_text(text)) > cfg.max_chars:
        return None, ('text_too_long', {'chars': len(norm_text(text))})

    # 3. LeakCheck v2 (check both raw and normalized forms)
    if leak.hit(raw_text) or leak.hit(text):
        src_hit = leak.match_source(raw_text) or leak.match_source(text) if isinstance(leak, LeakCheckV2) else 'benchmark'
        return None, ('benchmark_leak', {'matched': src_hit})

    # 4. Mandatory TTS-contamination check requirement on web/YODAS real sources
    src_info = SOURCES.get(clip.source, {})
    needs_det = bool(src_info.get('needs_contamination_check', False))
    if needs_det and cfg.require_contamination_filter and detector is None:
        raise ValueError(
            f'Source {clip.source!r} requires a TTSContaminationDetector '
            f'(pass detector=TTSContaminationDetector(...) or set require_contamination_filter=False).'
        )

    # 5. Decode audio & preserve native SR for accurate bandwidth measurement
    wav_native, native_sr = _resolve_raw_audio(clip)
    if wav_native.ndim > 1:
        wav_native = wav_native.mean(axis=-1).astype(np.float32)
    if len(wav_native) == 0 or not np.all(np.isfinite(wav_native)):
        return None, ('invalid_audio', {})

    # Edge-only natural trim (NEVER strips internal pauses!)
    trimmed_native, trim_info = trim_edges_natural(wav_native, native_sr, pad_ms=cfg.edge_pad_ms)
    if trimmed_native is None or len(trimmed_native) == 0:
        return None, ('silence', {})

    dur_s = len(trimmed_native) / float(native_sr)
    if not (cfg.min_s <= dur_s <= cfg.max_s):
        return None, ('duration', {'dur_s': round(dur_s, 3)})

    if float((np.abs(trimmed_native) >= 0.999).mean()) > cfg.max_clip_frac:
        return None, ('clipping', {})

    # Measure native bandwidth before downsampling (e.g. 48 kHz studio/YODAS)
    native_bw_hz = estimate_bandwidth_hz(trimmed_native, native_sr)
    meta_bw = clip.meta.get('bandwidth') or clip.meta.get('bw_hz') or clip.meta.get('bandwidth_hz')
    eff_bw_hz = float(meta_bw) if meta_bw is not None else native_bw_hz

    wav = resample_audio(trimmed_native, native_sr, cfg.target_sr)
    wav = level_audio(wav)

    # 6. Naturalness & acoustic metadata
    acoustics = measure_naturalness(wav, cfg.target_sr, text)
    acoustics['bw_hz'] = round(eff_bw_hz, 1)

    if not (cfg.min_cps <= acoustics['chars_per_s'] <= cfg.max_cps):
        return None, ('speaking_rate', {'chars_per_s': acoustics['chars_per_s']})

    if clip.kind == 'real' and acoustics['snr_db'] < cfg.min_snr_db:
        return None, ('low_snr', {'snr_db': acoustics['snr_db']})

    bw_floor = cfg.min_bw_hz if meta_bw is not None else min(cfg.min_bw_hz, 0.85 * (native_sr / 2.0))
    if bw_floor > 0.0 and eff_bw_hz < bw_floor:
        return None, ('low_bandwidth', {'bw_hz': eff_bw_hz})

    # 7. Run TTS-contamination detector if required or supplied for real speech
    tts_prob: Optional[float] = None
    if detector is not None and (needs_det or clip.kind == 'real'):
        is_clean, tts_prob = detector.check(wav, cfg.target_sr)
        if not is_clean:
            return None, ('tts_contaminated', {'tts_prob': round(tts_prob, 4)})

    # 8. Speaker tag inference
    speaker = clip.speaker
    if speaker is None:
        f0 = acoustics.get('f0_med_hz')
        if f0 is not None:
            speaker = MALE if f0 < 165.0 else FEMALE
        else:
            speaker = MALE

    # 9. Style & acoustic tags
    style_tags = extract_style_tags(clip.meta, acoustics, source=clip.source)

    metadata = {
        'key': clip.key,
        'source': clip.source,
        'kind': clip.kind,
        'licence': clip.licence,
        'speaker': int(speaker),
        'text': text,
        'text_raw': raw_text,
        'style_tags': style_tags,
        'pause_count': acoustics['pause_count'],
        'pause_s': acoustics['pause_s'],
        'max_pause_s': acoustics['max_pause_s'],
        'chars_per_s': acoustics['chars_per_s'],
        'snr_db': acoustics['snr_db'],
        'bw_hz': acoustics['bw_hz'],
        'f0_med_hz': acoustics['f0_med_hz'],
        'dur_s': acoustics['dur_s'],
        'lead_trimmed_s': trim_info['lead_trimmed_s'],
        'trail_trimmed_s': trim_info['trail_trimmed_s'],
    }
    if tts_prob is not None:
        metadata['tts_prob'] = round(tts_prob, 4)

    return PreparedClip(
        key=clip.key,
        wav=wav,
        sr=cfg.target_sr,
        text=text,
        text_raw=raw_text,
        speaker=int(speaker),
        source=clip.source,
        kind=clip.kind,
        licence=clip.licence,
        style_tags=style_tags,
        metadata=metadata,
    ), None


# ---------------------------------------------------------------------------
# Balanced Mixture Planner (default 60% synthetic Alania + 40% real speech)
# ---------------------------------------------------------------------------
class MixturePlanner:
    """Duration-balanced mixture planner for v4 pretraining and mid-training manifests."""

    def __init__(
        self,
        *,
        synth_frac: float = DEFAULT_SYNTH_FRAC,
        real_frac: Optional[float] = None,
        source_weights: Optional[Dict[str, float]] = None,
        real_subweights: Optional[Dict[str, float]] = None,
    ) -> None:
        if source_weights is not None:
            total = sum(v for v in source_weights.values() if v > 0)
            if total <= 0:
                raise ValueError('source_weights must contain positive weights')
            self.source_weights: Optional[Dict[str, float]] = {k: v / total for k, v in source_weights.items() if v > 0}
            self.synth_frac = synth_frac
            self.real_frac = 1.0 - synth_frac
        else:
            if real_frac is None:
                real_frac = 1.0 - synth_frac
            if synth_frac < 0 or real_frac < 0 or not math.isclose(synth_frac + real_frac, 1.0, abs_tol=1e-6):
                raise ValueError(f'synth_frac ({synth_frac}) + real_frac ({real_frac}) must equal 1.0')
            self.source_weights = None
            self.synth_frac = float(synth_frac)
            self.real_frac = float(real_frac)
        self.real_subweights = dict(real_subweights or DEFAULT_REAL_SUBWEIGHTS)

    def _resolve_weights(self, pools: Dict[str, Sequence[Dict[str, Any]]]) -> Dict[str, float]:
        active = {k: v for k, v in pools.items() if len(v) > 0}
        if not active:
            raise ValueError('No non-empty source pools provided')

        if self.source_weights is not None:
            present = {k: self.source_weights[k] for k in active if k in self.source_weights}
            if not present:
                raise ValueError(f'None of the pool keys {list(active)} match source_weights {list(self.source_weights)}')
            z = sum(present.values())
            return {k: v / z for k, v in present.items()}

        synth_keys = [
            k for k, rows in active.items()
            if SOURCES.get(k, {}).get('kind') == 'synthetic' or rows[0].get('kind') == 'synthetic'
        ]
        real_keys = [k for k in active if k not in synth_keys]

        weights: Dict[str, float] = {}
        if synth_keys and real_keys:
            for k in synth_keys:
                weights[k] = self.synth_frac / len(synth_keys)
            raw_r = {k: self.real_subweights.get(k, 1.0) for k in real_keys}
            z_r = sum(raw_r.values())
            for k in real_keys:
                weights[k] = self.real_frac * raw_r[k] / z_r
        elif synth_keys:
            for k in synth_keys:
                weights[k] = 1.0 / len(synth_keys)
        else:
            raw_r = {k: self.real_subweights.get(k, 1.0) for k in real_keys}
            z_r = sum(raw_r.values())
            for k in real_keys:
                weights[k] = raw_r[k] / z_r
        return weights

    def plan(
        self,
        pools: Dict[str, Sequence[Dict[str, Any]]],
        target_hours: float,
        *,
        seed: int = 42,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Sample a duration-balanced manifest targeting `target_hours` total audio."""
        if target_hours <= 0:
            raise ValueError(f'target_hours must be > 0, got {target_hours}')
        rng = np.random.default_rng(seed)
        weights = self._resolve_weights(pools)
        target_s_total = target_hours * 3600.0

        selected: List[Dict[str, Any]] = []
        per_source_s: Dict[str, float] = collections.defaultdict(float)
        per_source_n: Dict[str, int] = collections.defaultdict(int)

        for src, frac in weights.items():
            rows = list(pools[src])
            want_s = target_s_total * frac
            got_s = 0.0
            pass_idx = 0
            while got_s < want_s:
                order = rng.permutation(len(rows))
                for i in order:
                    row = dict(rows[int(i)])
                    d = float(row.get('dur_s') or row.get('seconds') or 0.0)
                    if d <= 0:
                        continue
                    row.setdefault('source', src)
                    row.setdefault('kind', SOURCES.get(src, {}).get('kind', 'real'))
                    if pass_idx > 0:
                        row['repeat_pass'] = pass_idx
                    selected.append(row)
                    got_s += d
                    per_source_s[src] += d
                    per_source_n[src] += 1
                    if got_s >= want_s:
                        break
                pass_idx += 1
                if got_s == 0.0:
                    raise ValueError(f'Source pool {src!r} has no clips with positive dur_s')

        # Deterministic interleave / shuffle
        perm = rng.permutation(len(selected))
        manifest = [selected[int(i)] for i in perm]

        total_s = sum(per_source_s.values())
        synth_s = sum(
            s for src, s in per_source_s.items()
            if SOURCES.get(src, {}).get('kind') == 'synthetic'
            or (pools[src] and pools[src][0].get('kind') == 'synthetic')
        )
        real_s = total_s - synth_s

        pauses = [float(r['pause_count']) for r in manifest if 'pause_count' in r]
        cps_vals = [float(r['chars_per_s']) for r in manifest if 'chars_per_s' in r]
        report = {
            'target_hours': round(target_hours, 4),
            'realized_hours': round(total_s / 3600.0, 4),
            'total_clips': len(manifest),
            'synth_frac': round(synth_s / max(total_s, 1e-9), 4),
            'real_frac': round(real_s / max(total_s, 1e-9), 4),
            'target_weights': {k: round(v, 4) for k, v in weights.items()},
            'per_source_hours': {k: round(v / 3600.0, 4) for k, v in per_source_s.items()},
            'per_source_frac': {k: round(v / max(total_s, 1e-9), 4) for k, v in per_source_s.items()},
            'per_source_clips': dict(per_source_n),
            'mean_pause_count': round(float(np.mean(pauses)), 3) if pauses else None,
            'mean_chars_per_s': round(float(np.mean(cps_vals)), 2) if cps_vals else None,
        }
        return manifest, report


def write_manifest(rows: Sequence[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.part'
    with open(tmp, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def read_manifest(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ---------------------------------------------------------------------------
# Resumable v4 Feature Shard Builder (AudioVAE2 25Hzx64 or Mel 93.75Hzx100)
# ---------------------------------------------------------------------------
class _AudioVAE2Adapter:
    """Lazy wrapper around exp/audiovae2.AudioVAE2."""

    def __init__(self, device: str = 'cpu', path: Optional[str] = None) -> None:
        from exp.audiovae2 import AudioVAE2
        self.vae = AudioVAE2.from_pretrained(device=device, path=path)

    def encode_batch(self, wavs: Sequence[np.ndarray], sr: int) -> List[np.ndarray]:
        zs = self.vae.encode_batch(list(wavs), sr=sr)
        return [z.detach().cpu().numpy().astype(np.float16) for z in zs]


class _MelAdapter:
    """Lazy wrapper around exp/mel_vocoder.MelSpec."""

    def __init__(self, device: str = 'cpu') -> None:
        import torch
        from exp.mel_vocoder import MelSpec
        self.device = device
        self.mel = MelSpec().to(device)

    def encode_batch(self, wavs: Sequence[np.ndarray], sr: int) -> List[np.ndarray]:
        import torch
        out: List[np.ndarray] = []
        for w in wavs:
            x24 = resample_audio(w, sr, SR)
            m = self.mel(torch.from_numpy(x24).to(self.device))
            out.append(m.detach().cpu().numpy().astype(np.float16))
        return out


class V4ShardBuilder:
    """Resumable continuous-feature shard builder compatible with `exp/lab_v4_codec.py`.

    Writes atomic `.npz` shards (keys: `feat`, `lens`, `text`, `text_lens`, `speaker`)
    or `.pt` shards, plus companion `.jsonl` naturalness metadata sidecars and
    `rejected.jsonl` logs. Resumes cleanly across restarts by skipping finished keys.
    """

    def __init__(
        self,
        out_dir: str,
        *,
        feat: str = 'audiovae2',
        fmt: str = 'npz',
        prefix: str = 'v4_shard',
        encoder: Optional[Any] = None,
        device: str = 'cpu',
        per_shard: int = 2000,
        batch_size: int = 16,
    ) -> None:
        if feat not in ('audiovae2', 'mel'):
            raise ValueError(f'feat must be "audiovae2" or "mel", got {feat!r}')
        if fmt not in ('npz', 'pt'):
            raise ValueError(f'fmt must be "npz" or "pt", got {fmt!r}')

        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self.feat = feat
        self.fmt = fmt
        self.prefix = prefix
        self.device = device
        self.per_shard = int(per_shard)
        self.batch_size = int(batch_size)
        self._encoder = encoder

        self._wait: List[PreparedClip] = []
        self._buf: List[Tuple[np.ndarray, np.ndarray, int, Dict[str, Any]]] = []
        self.done: set[str] = set()
        self.clips: int = 0
        self.seconds: float = 0.0
        self.reasons: collections.Counter[str] = collections.Counter()
        self.shard_paths: List[str] = []

        self.rej_path = os.path.join(out_dir, 'rejected.jsonl')
        self.next_shard = 0
        self._load_existing()

    def _load_existing(self) -> None:
        pattern = os.path.join(self.out_dir, f'{self.prefix}_*.{self.fmt}')
        for p in sorted(glob.glob(pattern)):
            if p.endswith(f'.part.{self.fmt}'):
                continue
            m = re.search(rf'{re.escape(self.prefix)}_(\d+)\.{self.fmt}$', p)
            if m:
                self.next_shard = max(self.next_shard, int(m.group(1)) + 1)
            self.shard_paths.append(p)
            meta_p = p[:-(len(self.fmt) + 1)] + '.jsonl'
            if os.path.exists(meta_p):
                with open(meta_p, encoding='utf-8') as f:
                    for line in f:
                        try:
                            row = json.loads(line)
                            self.done.add(row['key'])
                            self.clips += 1
                            self.seconds += float(row.get('dur_s', 0.0))
                        except (json.JSONDecodeError, KeyError):
                            pass

        if os.path.exists(self.rej_path):
            with open(self.rej_path, encoding='utf-8') as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        self.done.add(row['key'])
                        self.reasons[row['reason']] += 1
                    except (json.JSONDecodeError, KeyError):
                        pass

    def _get_encoder(self) -> Any:
        if self._encoder is None:
            self._encoder = _AudioVAE2Adapter(self.device) if self.feat == 'audiovae2' else _MelAdapter(self.device)
        return self._encoder

    def add(self, clip: PreparedClip) -> None:
        if clip.key in self.done:
            return
        self._wait.append(clip)
        self.done.add(clip.key)
        self.clips += 1
        self.seconds += float(clip.metadata.get('dur_s', len(clip.wav) / float(clip.sr)))
        if len(self._wait) >= self.batch_size:
            self._encode_wait()
        if len(self._buf) >= self.per_shard:
            self.flush()

    def reject(self, key: str, reason: str, **detail: Any) -> None:
        if key in self.done:
            return
        self.done.add(key)
        self.reasons[reason] += 1
        with open(self.rej_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps({'key': key, 'reason': reason, **detail}, ensure_ascii=False) + '\n')

    def _encode_wait(self) -> None:
        if not self._wait:
            return
        enc = self._get_encoder()
        # Sort by waveform length for efficient padded batch encoding
        ordered = sorted(self._wait, key=lambda c: len(c.wav))
        # Group by sample rate in case clips differ (usually identical target_sr)
        sr0 = ordered[0].sr
        wavs = [c.wav if c.sr == sr0 else resample_audio(c.wav, c.sr, sr0) for c in ordered]
        feats = enc.encode_batch(wavs, sr0)
        for clip, f_arr in zip(ordered, feats):
            arr = f_arr.detach().cpu().numpy() if hasattr(f_arr, 'detach') else np.asarray(f_arr)
            arr = arr.astype(np.float16)
            ids = np.array(encode_text(clip.text), dtype=np.int16)
            meta = dict(clip.metadata)
            meta['feat'] = self.feat
            meta['feat_frames'] = int(len(arr))
            meta['feat_dim'] = int(arr.shape[-1])
            self._buf.append((arr, ids, int(clip.speaker), meta))
        self._wait = []

    def flush(self) -> Optional[str]:
        self._encode_wait()
        if not self._buf:
            return None
        stem = os.path.join(self.out_dir, f'{self.prefix}_{self.next_shard:04d}')
        meta_path = stem + '.jsonl'
        meta_tmp = stem + '.part.jsonl'
        with open(meta_tmp, 'w', encoding='utf-8') as f:
            for _, _, _, m in self._buf:
                f.write(json.dumps(m, ensure_ascii=False) + '\n')
        os.replace(meta_tmp, meta_path)

        feat_cat = np.concatenate([b[0] for b in self._buf], axis=0)
        lens = np.array([len(b[0]) for b in self._buf], dtype=np.int32)
        text_cat = np.concatenate([b[1] for b in self._buf], axis=0).astype(np.int16)
        text_lens = np.array([len(b[1]) for b in self._buf], dtype=np.int32)
        speakers = np.array([b[2] for b in self._buf], dtype=np.int8)

        out_path = f'{stem}.{self.fmt}'
        tmp_path = f'{stem}.part.{self.fmt}'
        if self.fmt == 'npz':
            np.savez(
                tmp_path,
                feat=feat_cat,
                lens=lens,
                text=text_cat,
                text_lens=text_lens,
                speaker=speakers,
            )
            os.replace(tmp_path, out_path)
        else:
            import torch
            torch.save(
                {
                    'feat': torch.from_numpy(feat_cat),
                    'lens': torch.from_numpy(lens),
                    'text': torch.from_numpy(text_cat),
                    'text_lens': torch.from_numpy(text_lens),
                    'speaker': torch.from_numpy(speakers),
                    'meta': [b[3] for b in self._buf],
                    'feat_kind': self.feat,
                },
                tmp_path,
            )
            os.replace(tmp_path, out_path)

        self.shard_paths.append(out_path)
        self.next_shard += 1
        self._buf = []
        return out_path

    def ingest_clips(
        self,
        clips: Iterable[RawClip],
        cfg: PrepConfig,
        leak: LeakCheck,
        detector: Optional[TTSContaminationDetector] = None,
        *,
        max_hours: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Preprocess and cache a stream of RawClips, skipping already-processed keys."""
        for clip in clips:
            if max_hours is not None and self.seconds >= max_hours * 3600.0:
                break
            if clip.key in self.done:
                continue
            prepped, rej = preprocess_clip(clip, cfg, leak, detector=detector)
            if rej is not None:
                reason, detail = rej
                self.reject(clip.key, reason, **detail)
            elif prepped is not None:
                self.add(prepped)
        self.flush()
        return self.summary()

    def summary(self) -> Dict[str, Any]:
        total = self.clips + sum(self.reasons.values())
        return {
            'clips': self.clips,
            'hours': round(self.seconds / 3600.0, 4),
            'kept_frac': round(self.clips / max(1, total), 4),
            'shards': list(self.shard_paths),
            'rejected': dict(self.reasons.most_common()),
        }


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description='Data Engine v2: open Turkish speech ingestion & AudioVAE2/Mel caching')
    ap.add_argument('--source', required=True, choices=sorted(SOURCES.keys()))
    ap.add_argument('--out', required=True, help='Output directory for feature shards and metadata JSONL')
    ap.add_argument('--feat', default='audiovae2', choices=('audiovae2', 'mel'))
    ap.add_argument('--fmt', default='npz', choices=('npz', 'pt'))
    ap.add_argument('--hours', type=float, default=None)
    ap.add_argument('--shards', type=int, nargs=2, default=[0, 1], help='Alania synth shard range [start, end)')
    ap.add_argument('--edge_pad_ms', type=float, default=80.0)
    ap.add_argument('--min_snr', type=float, default=15.0)
    ap.add_argument('--min_bw', type=float, default=0.0)
    ap.add_argument('--tts_threshold', type=float, default=0.5)
    ap.add_argument('--cache_dir', default=None, help='Local cache directory for benchmark LeakCheck JSONLs')
    ap.add_argument('--val_texts', nargs='*', default=[], help='Extra validation/held-out text files (.jsonl/.json/.txt) for LeakCheck')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--per_shard', type=int, default=2000)
    a = ap.parse_args(argv)

    extra_val = load_val_texts(a.val_texts) if a.val_texts else ()
    leak = build_leak_check(val_texts=extra_val, cache_dir=a.cache_dir, include_held_out=True)
    needs_det = SOURCES[a.source]['needs_contamination_check']
    detector = TTSContaminationDetector(threshold=a.tts_threshold, device=a.device) if needs_det else None

    min_bw = a.min_bw if a.min_bw > 0 else (16000.0 if a.source == 'alania_captions' else 0.0)
    cfg = PrepConfig(edge_pad_ms=a.edge_pad_ms, min_snr_db=a.min_snr, min_bw_hz=min_bw)

    builder = V4ShardBuilder(
        a.out,
        feat=a.feat,
        fmt=a.fmt,
        prefix=a.source,
        device=a.device,
        per_shard=a.per_shard,
    )

    if a.source == 'alania_captions':
        stream = iter_alania_captions(min_bw_hz=min_bw, yodas3_cache_dir='/tmp/yodas3_captions_cache', done_keys=builder.done)
    elif a.source == 'freya_yodas':
        stream = iter_freya_yodas()
    elif a.source == 'antalia_voice':
        stream = iter_antalia_voice()
    elif a.source == 'emotional_tr':
        stream = iter_emotional_tr()
    elif a.source == 'omnivoice_tr':
        stream = iter_omnivoice_tr()
    elif a.source == 'tsc_clean':
        stream = iter_tsc_clean()
    else:
        stream = iter_alania_synth(shards=range(a.shards[0], a.shards[1]))

    summary = builder.ingest_clips(stream, cfg, leak, detector=detector, max_hours=a.hours)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
