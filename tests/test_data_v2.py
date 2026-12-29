"""Comprehensive offline unit tests for src/tr_normalize.py and pipeline/sources_v2.py.

Zero network calls, zero GPU/model downloads: uses synthetic audio waveforms and
mocked encoders/scorers/loaders. Compatible with both `unittest` and `pytest`.
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import tempfile
import unittest
from typing import List, Sequence

import numpy as np
import soundfile as sf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.common import FEMALE, MALE, SR, norm_text
from src.tr_normalize import (
    attach_turkish_suffix,
    digits_to_words,
    normalize_turkish,
    ordinal_to_words,
    tr_lower,
    tr_upper,
)
from pipeline.sources_v2 import (
    DEFAULT_HELD_OUT,
    LeakCheckV2,
    MixturePlanner,
    PrepConfig,
    RawClip,
    SOURCES,
    TTSContaminationDetector,
    V4ShardBuilder,
    VAE_DIM,
    VAE_FPS,
    MEL_DIM,
    MEL_FPS,
    build_leak_check,
    estimate_bandwidth_hz,
    extract_style_tags,
    is_open_licence,
    iter_alania_captions,
    iter_alania_synth,
    iter_antalia_voice,
    iter_emotional_tr,
    iter_freya_yodas,
    iter_tsc_clean,
    load_val_texts,
    measure_naturalness,
    preprocess_clip,
    read_manifest,
    trim_edges_natural,
    write_manifest,
)


# ---------------------------------------------------------------------------
# Synthetic audio & fake encoder helpers (pure numpy/scipy, zero downloads)
# ---------------------------------------------------------------------------
def make_voice(sec: float, sr: int = SR, f0: float = 120.0, seed: int = 0, noise: float = 0.0004,
               high_harmonics: bool = False) -> np.ndarray:
    """Harmonic voice-like signal with syllable-rate amplitude modulation."""
    t = np.arange(int(round(sec * sr)), dtype=np.float64) / sr
    rng = np.random.default_rng(seed)
    x = sum(np.sin(2.0 * np.pi * f0 * k * t) / k for k in range(1, 14))
    if high_harmonics and sr >= 32000:
        # Inject realistic upper-band harmonic/fricative energy up to ~18 kHz
        for freq in (6000.0, 9500.0, 13000.0, 16500.0, 18000.0):
            if freq < sr / 2.0 - 500.0:
                x = x + 0.08 * np.sin(2.0 * np.pi * freq * t)
    env = 0.6 + 0.4 * np.sin(2.0 * np.pi * 4.0 * t)
    sig = 0.12 * x * env + noise * rng.standard_normal(len(t))
    return sig.astype(np.float32)


def make_silence(sec: float, sr: int = SR, noise: float = 0.0002, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (noise * rng.standard_normal(int(round(sec * sr)))).astype(np.float32)


def wav_to_bytes(wav: np.ndarray, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format='WAV')
    return buf.getvalue()


class FakeAudioVAE2Encoder:
    """Deterministic stand-in for exp/audiovae2.AudioVAE2 (25 Hz x 64-dim)."""

    def encode_batch(self, wavs: Sequence[np.ndarray], sr: int) -> List[np.ndarray]:
        out = []
        for w in wavs:
            n_frames = max(1, math.ceil((len(w) / float(sr)) * VAE_FPS))
            rng = np.random.default_rng(len(w))
            out.append(rng.standard_normal((n_frames, VAE_DIM)).astype(np.float32))
        return out


class FakeMelEncoder:
    """Deterministic stand-in for exp/mel_vocoder.MelSpec (93.75 Hz x 100-dim)."""

    def encode_batch(self, wavs: Sequence[np.ndarray], sr: int) -> List[np.ndarray]:
        out = []
        for w in wavs:
            n_frames = max(1, math.ceil((len(w) / float(sr)) * MEL_FPS))
            rng = np.random.default_rng(len(w) + 7)
            out.append(rng.standard_normal((n_frames, MEL_DIM)).astype(np.float32))
        return out


# ---------------------------------------------------------------------------
# 1. Turkish Text Normalizer tests (src/tr_normalize.py)
# ---------------------------------------------------------------------------
class TestTurkishNormalizer(unittest.TestCase):
    def test_dotted_and_dotless_case(self) -> None:
        self.assertEqual(tr_lower('İSTANBUL IŞIK ÇAĞRI ÖĞÜT'), 'istanbul ışık çağrı öğüt')
        self.assertNotIn('\u0307', tr_lower('İSTANBUL'))
        self.assertEqual(tr_lower('I\u0307zmir'), 'izmir')
        self.assertEqual(tr_upper('istanbul ışık'), 'İSTANBUL IŞIK')
        self.assertEqual(
            normalize_turkish('İSTANBUL ve IŞIK', preserve_punct=True, lowercase=True),
            'istanbul ve ışık',
        )

    def test_cardinals_and_ordinals(self) -> None:
        self.assertEqual(digits_to_words(0), 'sıfır')
        self.assertEqual(digits_to_words(1000), 'bin')
        self.assertEqual(digits_to_words(2024), 'iki bin yirmi dört')
        self.assertEqual(digits_to_words(1_250_000), 'bir milyon iki yüz elli bin')
        self.assertEqual(ordinal_to_words(3), 'üçüncü')
        self.assertEqual(ordinal_to_words(4), 'dördüncü')
        self.assertEqual(ordinal_to_words(21), 'yirmi birinci')

        self.assertEqual(normalize_turkish('3. kat'), 'üçüncü kat')
        self.assertEqual(normalize_turkish('1. sırada'), 'birinci sırada')
        self.assertEqual(normalize_turkish('2. Dünya Savaşı'), 'ikinci Dünya Savaşı')
        self.assertEqual(normalize_turkish('Numaram 3. Tamam.'), 'Numaram üç. Tamam.')
        self.assertEqual(normalize_turkish("2.'si geldi."), 'ikincisi geldi.')
        self.assertEqual(normalize_turkish('Toplam 30.100 kişi.'), 'Toplam otuz bin yüz kişi.')

    def test_decimals(self) -> None:
        self.assertEqual(normalize_turkish('3,14'), 'üç virgül on dört')
        self.assertEqual(normalize_turkish('0,05'), 'sıfır virgül sıfır beş')
        self.assertEqual(normalize_turkish('9,00'), 'dokuz virgül sıfır sıfır')
        self.assertEqual(normalize_turkish("3,14'ten büyük"), 'üç virgül on dörtten büyük')

    def test_clock_times(self) -> None:
        self.assertEqual(normalize_turkish('14:30'), 'on dört otuz')
        self.assertEqual(normalize_turkish('09:05'), 'dokuz sıfır beş')
        self.assertEqual(normalize_turkish("Saat 14:30'da gel."), 'Saat on dört otuzda gel.')
        self.assertEqual(normalize_turkish("Saat 15:00'te buluşalım."), 'Saat on beşte buluşalım.')
        self.assertEqual(normalize_turkish('00:00'), 'sıfır sıfır')

    def test_dates(self) -> None:
        self.assertEqual(normalize_turkish('02.09.2024'), 'iki Eylül iki bin yirmi dört')
        self.assertEqual(
            normalize_turkish("29.10.1923'te ilan edildi."),
            'yirmi dokuz Ekim bin dokuz yüz yirmi üçte ilan edildi.',
        )
        self.assertEqual(
            normalize_turkish("02.09.2024'de başladı."),
            'iki Eylül iki bin yirmi dörtte başladı.',
        )

    def test_percentages_currency_and_units(self) -> None:
        self.assertEqual(normalize_turkish('%25'), 'yüzde yirmi beş')
        self.assertEqual(normalize_turkish("%25'i"), 'yüzde yirmi beşi')
        self.assertEqual(normalize_turkish("%2,9'luk artış"), 'yüzde iki virgül dokuzluk artış')
        self.assertEqual(normalize_turkish('250 TL'), 'iki yüz elli lira')
        self.assertEqual(normalize_turkish("1.500 TL'ye aldık."), 'bin beş yüz liraya aldık.')
        self.assertEqual(normalize_turkish('$10'), 'on dolar')
        self.assertEqual(normalize_turkish('€5'), 'beş euro')
        self.assertEqual(normalize_turkish('₺100'), 'yüz lira')

        self.assertEqual(normalize_turkish('500 mg'), 'beş yüz miligram')
        self.assertEqual(normalize_turkish('2,5 kg'), 'iki virgül beş kilogram')
        self.assertEqual(normalize_turkish('100 km'), 'yüz kilometre')
        self.assertEqual(normalize_turkish('15 cm'), 'on beş santimetre')
        self.assertEqual(normalize_turkish('250 ml'), 'iki yüz elli mililitre')
        self.assertEqual(normalize_turkish('16 GB'), 'on altı gigabayt')
        self.assertEqual(normalize_turkish('512 MB'), 'beş yüz on iki megabayt')
        self.assertEqual(normalize_turkish("100 km'lik yol"), 'yüz kilometrelik yol')

    def test_acronyms(self) -> None:
        self.assertEqual(normalize_turkish('TBMM'), 'te be me me')
        self.assertEqual(normalize_turkish('TRT'), 'te re te')
        self.assertEqual(normalize_turkish('YKS'), 'ye ke se')
        self.assertEqual(normalize_turkish('TÜBİTAK'), 'tübitak')
        self.assertEqual(normalize_turkish('SGK'), 'se ge ka')
        self.assertEqual(normalize_turkish('KDV'), 'ke de ve')

        self.assertEqual(normalize_turkish("TRT'nin yayını"), "te re te'nin yayını")
        self.assertEqual(normalize_turkish("TBMM'de görüşüldü."), "te be me me'de görüşüldü.")
        self.assertEqual(normalize_turkish("SGK'ya başvurdu."), "se ge ka'ya başvurdu.")
        self.assertEqual(normalize_turkish("TÜBİTAK'ın projesi"), "tübitak'ın projesi")
        self.assertEqual(normalize_turkish("KDV'si dahil."), "ke de ve'si dahil.")

    def test_vowel_harmony_and_consonant_mutation(self) -> None:
        # Exact brief examples
        self.assertEqual(normalize_turkish("2024'te"), 'iki bin yirmi dörtte')
        self.assertEqual(normalize_turkish("15'i"), 'on beşi')
        self.assertEqual(normalize_turkish("100'de"), 'yüzde')

        # Auto-correction of consonant hardening (f,s,t,k,ç,ş,h,p) & voicing
        self.assertEqual(normalize_turkish("2024'de"), 'iki bin yirmi dörtte')
        self.assertEqual(normalize_turkish("15'den"), 'on beşten')
        self.assertEqual(normalize_turkish("40'da"), 'kırkta')
        self.assertEqual(normalize_turkish("100'te"), 'yüzde')
        self.assertEqual(normalize_turkish("2020'te"), 'iki bin yirmide')

        # Stem-final softening (dört -> dörd- before vowel; kırk / üç do NOT soften)
        self.assertEqual(normalize_turkish("4'ü"), 'dördü')
        self.assertEqual(normalize_turkish("4'e"), 'dörde')
        self.assertEqual(normalize_turkish("2024'ün"), 'iki bin yirmi dördün')
        self.assertEqual(normalize_turkish("40'ı"), 'kırkı')
        self.assertEqual(normalize_turkish("3'ü"), 'üçü')

        # Buffer consonants after vowel-final stems (iki, altı, yirmi, elli)
        self.assertEqual(normalize_turkish("2'si"), 'ikisi')
        self.assertEqual(normalize_turkish("6'sı"), 'altısı')
        self.assertEqual(normalize_turkish("20'sinde"), 'yirmisinde')
        self.assertEqual(normalize_turkish("1980'lerde"), 'bin dokuz yüz seksenlerde')
        self.assertEqual(attach_turkish_suffix('beş', 'da'), 'beşte')

        # All 8 Fıstıkçı Şahap voiceless consonants harden d -> t
        for stem, suf, expected in [
            ('sınıf', 'da', 'sınıfta'),
            ('otobüs', 'de', 'otobüste'),
            ('dört', 'de', 'dörtte'),
            ('kırk', 'dan', 'kırktan'),
            ('üç', 'den', 'üçten'),
            ('beş', 'den', 'beşten'),
            ('sabah', 'dan', 'sabahtan'),
            ('kitap', 'da', 'kitapta'),
        ]:
            self.assertEqual(attach_turkish_suffix(stem, suf), expected)

    def test_preserve_punct_flag(self) -> None:
        raw = 'Merhaba, saat 14:30 oldu! Hazır mısın?'
        self.assertEqual(normalize_turkish(raw, preserve_punct=True), 'Merhaba, saat on dört otuz oldu! Hazır mısın?')
        self.assertEqual(normalize_turkish(raw, preserve_punct=False), 'Merhaba saat on dört otuz oldu Hazır mısın')


# ---------------------------------------------------------------------------
# 2. LeakCheck v2 tests (Freya-TR-Eval + Antalia-eval + val_texts)
# ---------------------------------------------------------------------------
class TestLeakCheckV2(unittest.TestCase):
    def test_freya_antalia_val_and_normalized_matching(self) -> None:
        freya = ['Bugün İstanbul çok güneşli ve oldukça sıcak olacak.']
        antalia = ['Toplantımız 02.09.2024 tarihinde saat 14:30 için planlandı.']
        vals = ['Alperen doğal konuşma ritmini koruyor.']

        leak = build_leak_check(
            val_texts=vals,
            freya_texts=freya,
            antalia_texts=antalia,
        )
        self.assertIsInstance(leak, LeakCheckV2)
        # Exact + Turkish dotted/dotless case
        self.assertTrue(leak.hit('BUGÜN İSTANBUL ÇOK GÜNEŞLİ VE OLDUKÇA SICAK OLACAK!'))
        self.assertEqual(leak.match_source('bugün istanbul çok güneşli ve oldukça'), 'freya')

        # Antalia-eval match via normalized date & time!
        self.assertTrue(leak.hit('Toplantımız iki Eylül iki bin yirmi dört tarihinde saat on dört otuz için planlandı.'))
        self.assertEqual(
            leak.match_source('iki Eylül iki bin yirmi dört tarihinde'),
            'antalia',
        )

        # Validation text match
        self.assertTrue(leak.hit('Alperen doğal konuşma ritmini koruyor'))
        self.assertEqual(leak.match_source('Alperen doğal konuşma ritmini koruyor.'), 'val')

        # Clean sentence passes
        self.assertFalse(leak.hit('Yarın sabah kahve içip parka yürüyelim.'))
        self.assertIsNone(leak.match_source('Yarın sabah kahve içip parka yürüyelim.'))

    def test_held_out_default_protection_and_val_texts_loader(self) -> None:
        # Default build_leak_check includes me_read/val HELD_OUT automatically
        leak_default = build_leak_check(freya_texts=[], antalia_texts=[])
        for sent in DEFAULT_HELD_OUT:
            self.assertTrue(leak_default.hit(sent), sent)
            self.assertEqual(leak_default.match_source(sent), 'held_out')
        # Also catches normalized time variant of HELD_OUT[7]
        self.assertTrue(leak_default.hit('Şu anda 11:30dan sonra ilaç verilmemeli.'))

        # Can be explicitly disabled when needed
        leak_no_held = build_leak_check(freya_texts=[], antalia_texts=[], include_held_out=False)
        self.assertFalse(leak_no_held.hit(DEFAULT_HELD_OUT[0]))

        # load_val_texts reads .jsonl, .json, and .txt files cleanly
        with tempfile.TemporaryDirectory() as tmp:
            p_jsonl = os.path.join(tmp, 'v.jsonl')
            p_json = os.path.join(tmp, 'v.json')
            p_txt = os.path.join(tmp, 'v.txt')
            with open(p_jsonl, 'w', encoding='utf-8') as f:
                f.write(json.dumps({'text': 'Birinci doğrulama cümlesi buradadır.'}, ensure_ascii=False) + '\n')
            with open(p_json, 'w', encoding='utf-8') as f:
                json.dump([{'prompt': 'İkinci doğrulama cümlesi buradadır.'}], f, ensure_ascii=False)
            with open(p_txt, 'w', encoding='utf-8') as f:
                f.write('Üçüncü doğrulama cümlesi buradadır.\n')

            loaded = load_val_texts([p_jsonl, p_json, p_txt])
            self.assertEqual(len(loaded), 3)
            leak_val = build_leak_check(val_texts=loaded, freya_texts=[], antalia_texts=[])
            for s in loaded:
                self.assertTrue(leak_val.hit(s))
                self.assertEqual(leak_val.match_source(s), 'val')

    def test_offline_cache_roundtrip_and_fail_loud(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Write offline benchmark cache files
            with open(os.path.join(tmp, 'freya_tr_eval.jsonl'), 'w', encoding='utf-8') as f:
                f.write(json.dumps({'text': 'Freya kıyaslama cümlesi burada yer alıyor.'}, ensure_ascii=False) + '\n')
            with open(os.path.join(tmp, 'antalia_eval.jsonl'), 'w', encoding='utf-8') as f:
                f.write(json.dumps({'prompt': 'Antalia değerlendirme cümlesi yüz yirmi örnekten biri.'}, ensure_ascii=False) + '\n')

            leak = build_leak_check(val_texts=['Özel doğrulama cümlesi.'], cache_dir=tmp)
            self.assertTrue(leak.hit('Freya kıyaslama cümlesi burada yer alıyor'))
            self.assertTrue(leak.hit('Antalia değerlendirme cümlesi yüz yirmi örnekten'))
            self.assertTrue(leak.hit('Özel doğrulama cümlesi'))

        # Without cache and with network blocked (simulated via empty missing cache + monkeypatched loader),
        # allow_offline_fallback=False fails loudly, allow_offline_fallback=True falls back cleanly.
        import pipeline.sources_v2 as sv2
        orig_freya, orig_antalia = sv2.load_freya_eval, sv2.load_antalia_eval
        try:
            def _boom(cache_dir=None):
                raise OSError('offline')
            sv2.load_freya_eval = _boom
            sv2.load_antalia_eval = _boom

            with self.assertRaises(RuntimeError):
                build_leak_check(val_texts=['test'], allow_offline_fallback=False)

            with self.assertWarns(RuntimeWarning):
                fallback_leak = build_leak_check(val_texts=['Özel tutulan cümle burada.'], allow_offline_fallback=True)
            self.assertTrue(fallback_leak.hit('Özel tutulan cümle burada.'))
        finally:
            sv2.load_freya_eval = orig_freya
            sv2.load_antalia_eval = orig_antalia


# ---------------------------------------------------------------------------
# 3. Naturalness-preserving audio prep, pauses, bandwidth, and style tags
# ---------------------------------------------------------------------------
class TestNaturalnessAudioPrep(unittest.TestCase):
    def test_edge_only_trim_preserves_internal_pauses_and_edge_breath(self) -> None:
        # 1.0s leading silence + 1.5s voice + 0.45s internal breath/pause + 1.5s voice + 1.0s trailing silence
        x = np.concatenate([
            make_silence(1.0, SR),
            make_voice(1.5, SR, f0=120.0, seed=1),
            make_silence(0.45, SR, seed=2),
            make_voice(1.5, SR, f0=120.0, seed=3),
            make_silence(1.0, SR, seed=4),
        ])
        trimmed, info = trim_edges_natural(x, SR, pad_ms=80.0)
        self.assertIsNotNone(trimmed)
        assert trimmed is not None

        # Expected duration: ~1.5 + 0.45 + 1.5 + 2*0.08 = ~3.61s (internal 0.45s pause NEVER stripped!)
        dur_s = len(trimmed) / float(SR)
        self.assertGreater(dur_s, 3.45)
        self.assertLess(dur_s, 3.80)
        self.assertGreater(info['lead_trimmed_s'], 0.80)
        self.assertGreater(info['trail_trimmed_s'], 0.80)

        # Verify internal pause is intact in naturalness measurement
        nat = measure_naturalness(trimmed, SR, 'Bugün hava çok güzel, biraz yürüyelim mi?')
        self.assertEqual(nat['pause_count'], 1)
        self.assertGreater(nat['pause_s'], 0.35)
        self.assertLess(nat['pause_s'], 0.55)
        self.assertGreater(nat['snr_db'], 20.0)
        self.assertGreater(nat['chars_per_s'], 8.0)

    def test_trim_pure_silence_returns_none_and_pad_bounds(self) -> None:
        trimmed, _ = trim_edges_natural(make_silence(2.0, SR), SR, pad_ms=80.0)
        self.assertIsNone(trimmed)
        with self.assertRaises(ValueError):
            PrepConfig(edge_pad_ms=20.0)  # Must stay in [60, 100] ms
        with self.assertRaises(ValueError):
            PrepConfig(edge_pad_ms=150.0)

    def test_bandwidth_estimation_narrow_vs_wide(self) -> None:
        sr = 48000
        wide = make_voice(2.0, sr=sr, f0=140.0, high_harmonics=True)
        narrow = make_voice(2.0, sr=sr, f0=140.0, high_harmonics=False)
        bw_wide = estimate_bandwidth_hz(wide, sr)
        bw_narrow = estimate_bandwidth_hz(narrow, sr)
        self.assertGreaterEqual(bw_wide, 16000.0)
        self.assertLess(bw_narrow, 6000.0)

    def test_style_tag_extraction(self) -> None:
        tags_studio = extract_style_tags(
            meta={'environment': 'studio', 'emotion': 'happy', 'style': 'laughter'},
            acoustics={'chars_per_s': 17.5, 'pause_count': 2, 'pause_s': 0.5, 'f0_med_hz': 115.0, 'snr_db': 35.0, 'bw_hz': 20000.0},
            source='emotional_tr',
        )
        self.assertIn('<studio>', tags_studio)
        self.assertIn('<pace_normal>', tags_studio)
        self.assertIn('<pause_natural>', tags_studio)
        self.assertIn('<pitch_low>', tags_studio)
        self.assertIn('<emo_happy>', tags_studio)
        self.assertIn('<style_laughter>', tags_studio)

        tags_wild = extract_style_tags(
            meta={'environment': 'wild room'},
            acoustics={'chars_per_s': 22.0, 'pause_count': 0, 'pause_s': 0.0, 'f0_med_hz': 230.0, 'snr_db': 16.0, 'bw_hz': 10000.0},
            source='alania_captions',
        )
        self.assertIn('<wild>', tags_wild)
        self.assertIn('<pace_fast>', tags_wild)
        self.assertIn('<pause_none>', tags_wild)
        self.assertIn('<pitch_high>', tags_wild)


# ---------------------------------------------------------------------------
# 4. TTS-contamination gating, open-licence enforcement, & 6 source iterators
# ---------------------------------------------------------------------------
class TestSourcesAndContaminationGating(unittest.TestCase):
    def test_open_licence_policy(self) -> None:
        for ok in ('MIT', 'Apache-2.0', 'CC-BY-4.0', 'CC-BY-3.0', 'CC-BY-SA-4.0', 'CC0-1.0',
                   'https://creativecommons.org/licenses/by/4.0/'):
            self.assertTrue(is_open_licence(ok), ok)
        for bad in (None, '', 'unknown', 'undeclared', 'All Rights Reserved', 'CC-BY-ND-4.0',
                    'https://creativecommons.org/licenses/by-nc-nd/4.0/', 'own recording'):
            self.assertFalse(is_open_licence(bad), str(bad))
        self.assertTrue(is_open_licence('own recording', allow_own=True))
        # Every registered source in SOURCES must have an approved open licence
        for name, spec in SOURCES.items():
            self.assertTrue(is_open_licence(spec['licence']), name)

    def test_tts_contamination_detector_gating(self) -> None:
        wav_clean = np.concatenate([make_silence(0.2), make_voice(2.2, f0=120.0, seed=10), make_silence(0.2)])
        wav_ai = np.concatenate([make_silence(0.2), make_voice(2.2, f0=220.0, seed=11), make_silence(0.2)])

        # Mock scorer: flags clips whose mean abs exceeds or matches high-pitch synthetic signature
        def fake_scorer(w: np.ndarray, sr: int) -> float:
            # Distinguish by spectral centroid / energy in 200-250 Hz band
            spec = np.abs(np.fft.rfft(w))
            freqs = np.fft.rfftfreq(len(w), 1.0 / sr)
            e_hi = float(spec[(freqs >= 200) & (freqs <= 250)].sum())
            e_lo = float(spec[(freqs >= 100) & (freqs <= 140)].sum()) + 1e-9
            return 0.88 if e_hi > e_lo else 0.08

        det = TTSContaminationDetector(threshold=0.5, scorer=fake_scorer)
        clean_ok, p_clean = det.check(wav_clean, SR)
        ai_ok, p_ai = det.check(wav_ai, SR)
        self.assertTrue(clean_ok)
        self.assertLess(p_clean, 0.2)
        self.assertFalse(ai_ok)
        self.assertGreater(p_ai, 0.8)

        cfg = PrepConfig(edge_pad_ms=80.0, min_snr_db=10.0)
        leak = build_leak_check(freya_texts=[], antalia_texts=[])

        clip_yodas_clean = RawClip(
            key='freya_yodas:1', audio=wav_clean, sr=SR,
            text='Bugün hava oldukça güzel görünüyor.', source='freya_yodas', licence='CC-BY-3.0', kind='real',
        )
        clip_yodas_ai = RawClip(
            key='freya_yodas:2', audio=wav_ai, sr=SR,
            text='Yarın sabah erkenden yola çıkacağız.', source='freya_yodas', licence='CC-BY-3.0', kind='real',
        )

        # Mandatory detector enforcement: omitting detector on YODAS source raises ValueError!
        with self.assertRaises(ValueError):
            preprocess_clip(clip_yodas_clean, cfg, leak, detector=None)

        prepped, rej = preprocess_clip(clip_yodas_clean, cfg, leak, detector=det)
        self.assertIsNone(rej)
        self.assertIsNotNone(prepped)
        assert prepped is not None
        self.assertLess(prepped.metadata['tts_prob'], 0.2)

        prepped2, rej2 = preprocess_clip(clip_yodas_ai, cfg, leak, detector=det)
        self.assertIsNone(prepped2)
        self.assertIsNotNone(rej2)
        assert rej2 is not None
        self.assertEqual(rej2[0], 'tts_contaminated')
        self.assertGreater(rej2[1]['tts_prob'], 0.8)

    def test_alania_captions_filters_and_all_six_source_iterators(self) -> None:
        wav48 = np.concatenate([make_silence(0.2, 48000), make_voice(2.0, 48000, f0=125.0, high_harmonics=True), make_silence(0.2, 48000)])
        wav24 = np.concatenate([make_silence(0.2, 24000), make_voice(2.0, 24000, f0=125.0), make_silence(0.2, 24000)])

        # 1. alania_captions: bandwidth >= 16000 and clean noise filter
        cap_rows = [
            {'utt_id': 'u_ok', 'text': 'Temiz kayıt buradadır.', 'bandwidth': 24000, 'noise_level': 'very clean', 'environment': 'studio'},
            {'utt_id': 'u_lowbw', 'text': 'Dar bant kayıt.', 'bandwidth': 8000, 'noise_level': 'clean'},
            {'utt_id': 'u_noisy', 'text': 'Gürültülü kayıt.', 'bandwidth': 24000, 'noise_level': 'very noisy'},
        ]
        caps = list(iter_alania_captions(
            captions_rows=cap_rows,
            audio_lookup=lambda uid, r: (wav48, 48000),
            min_bw_hz=16000.0,
        ))
        self.assertEqual([c.key for c in caps], ['alania_captions:u_ok'])
        self.assertEqual(caps[0].licence, 'CC-BY-3.0')

        # 1b. alania_captions real lazy join with espnet/yodas3 (audio_lookup=None, captions-only rows)
        yodas_stream = [
            {'utt_id': 'u_unmatched', 'audio': {'array': wav48, 'sampling_rate': 48000}},
            {'utt_id': 'u_lowbw', 'audio': {'array': wav48, 'sampling_rate': 48000}},
            {'utt_id': 'u_noisy', 'audio': {'array': wav48, 'sampling_rate': 48000}},
            {'utt_id': 'u_ok', 'audio': {'array': wav48, 'sampling_rate': 48000}},
        ]
        joined_caps = list(iter_alania_captions(
            captions_rows=cap_rows,
            yodas_rows=yodas_stream,
            audio_lookup=None,
            min_bw_hz=16000.0,
        ))
        self.assertEqual([c.key for c in joined_caps], ['alania_captions:u_ok'])
        self.assertEqual(joined_caps[0].sr, 48000)
        self.assertEqual(joined_caps[0].meta.get('environment'), 'studio')
        self.assertEqual(len(joined_caps[0].audio), len(wav48))

        # 2. emotional_tr: preserves emotion + style tags (whisper, laughter, sigh, normal)
        emo_rows = [
            {'id': 'e1', 'audio': {'array': wav48, 'sampling_rate': 48000}, 'text': 'Buna çok şaşırdım doğrusu!', 'emotion': 'surprise', 'style': 'whisper'},
            {'id': 'e2', 'audio': {'array': wav48, 'sampling_rate': 48000}, 'text': 'Gerçekten çok komik bir gündü.', 'emotion': 'happy', 'style': 'laughter'},
            {'id': 'e3', 'audio': {'array': wav48, 'sampling_rate': 48000}, 'text': 'Neyse artık yapacak bir şey yok.', 'emotion': 'sad', 'style': 'sigh'},
        ]
        emos = list(iter_emotional_tr(rows=emo_rows))
        self.assertEqual(len(emos), 3)
        self.assertEqual(emos[0].licence, 'Apache-2.0')
        cfg = PrepConfig(edge_pad_ms=80.0, min_snr_db=10.0)
        leak = build_leak_check(freya_texts=[], antalia_texts=[])
        p0, rej0 = preprocess_clip(emos[0], cfg, leak)
        self.assertIsNone(rej0)
        assert p0 is not None
        self.assertIn('<emo_surprise>', p0.style_tags)
        self.assertIn('<style_whisper>', p0.style_tags)
        self.assertIn('<studio>', p0.style_tags)

        # 3-6. freya_yodas, antalia_voice, tsc_clean, alania_synth
        fy = list(iter_freya_yodas(rows=[{'id': 'f1', 'audio': wav_to_bytes(wav24, 24000), 'text': 'Gerçek konuşma örneği.'}]))
        av = list(iter_antalia_voice(rows=[{'id': 'a1', 'audio': {'array': wav48, 'sampling_rate': 48000}, 'text': 'Stüdyo kaydı örneği.'}]))
        tc = list(iter_tsc_clean(rows=[{'id': 't1', 'audio': {'array': wav24, 'sampling_rate': 24000}, 'text': 'Temiz türkçe cümle.'}]))
        al = list(iter_alania_synth(rows=[{'id': 's1', 'audio': {'bytes': wav_to_bytes(wav24, 24000)}, 'text_spoken': 'Sentetik örnek cümle.', 'gender': 'male'}]))
        self.assertEqual(fy[0].source, 'freya_yodas')
        self.assertEqual(av[0].source, 'antalia_voice')
        self.assertEqual(tc[0].source, 'tsc_clean')
        self.assertEqual(al[0].source, 'alania_synth')
        self.assertEqual(al[0].kind, 'synthetic')

        # Undeclared licence must be rejected by preprocess_clip
        bad_clip = RawClip(
            key='scraped:1', audio=wav24, sr=24000, text='Lisanssız ses kaydı.',
            source='unknown_web', licence='undeclared', kind='real',
        )
        res, rej = preprocess_clip(bad_clip, cfg, leak)
        self.assertIsNone(res)
        assert rej is not None
        self.assertEqual(rej[0], 'unapproved_licence')

        # Overly fast speaking rate must be rejected
        fast_clip = RawClip(
            key='tsc_clean:fast', audio=wav24, sr=24000,
            text='Bu cümle iki saniyelik ses için kesinlikle çok ama çok fazla karakter içeriyor.',
            source='tsc_clean', licence='MIT', kind='real',
        )
        res_fast, rej_fast = preprocess_clip(fast_clip, cfg, leak)
        self.assertIsNone(res_fast)
        assert rej_fast is not None
        self.assertEqual(rej_fast[0], 'speaking_rate')

        # Measured narrowband clip rejected when min_bw_hz=16000
        narrow48 = np.concatenate([make_silence(0.2, 48000), make_voice(2.0, 48000, f0=125.0, high_harmonics=False), make_silence(0.2, 48000)])
        bw_cfg = PrepConfig(edge_pad_ms=80.0, min_snr_db=10.0, min_bw_hz=16000.0)
        bw_clip = RawClip(
            key='antalia_voice:narrow', audio=narrow48, sr=48000,
            text='Dar bantlı test kaydı.', source='antalia_voice', licence='CC-BY-4.0', kind='real',
        )
        res_bw, rej_bw = preprocess_clip(bw_clip, bw_cfg, leak)
        self.assertIsNone(res_bw)
        assert rej_bw is not None
        self.assertEqual(rej_bw[0], 'low_bandwidth')


# ---------------------------------------------------------------------------
# 5. Mixture Planner (60/40) & Resumable v4 Feature Shard Builder tests
# ---------------------------------------------------------------------------
class TestMixturePlannerAndShardBuilder(unittest.TestCase):
    def test_mixture_planner_default_60_40_ratio(self) -> None:
        pools = {
            'alania_synth': [
                {'key': f'syn:{i}', 'dur_s': 4.0, 'kind': 'synthetic', 'pause_count': 0, 'chars_per_s': 19.5}
                for i in range(60)
            ],
            'alania_captions': [
                {'key': f'cap:{i}', 'dur_s': 5.0, 'kind': 'real', 'pause_count': 1, 'chars_per_s': 17.0}
                for i in range(30)
            ],
            'emotional_tr': [
                {'key': f'emo:{i}', 'dur_s': 3.5, 'kind': 'real', 'pause_count': 1, 'chars_per_s': 16.5}
                for i in range(20)
            ],
            'antalia_voice': [
                {'key': f'ant:{i}', 'dur_s': 6.0, 'kind': 'real', 'pause_count': 2, 'chars_per_s': 17.5}
                for i in range(10)
            ],
        }
        planner = MixturePlanner(synth_frac=0.60, real_frac=0.40)
        manifest, report = planner.plan(pools, target_hours=0.5, seed=123)  # 1800s total

        self.assertAlmostEqual(report['synth_frac'], 0.60, delta=0.02)
        self.assertAlmostEqual(report['real_frac'], 0.40, delta=0.02)
        self.assertGreaterEqual(report['realized_hours'], 0.49)
        self.assertEqual(set(report['per_source_clips'].keys()), set(pools.keys()))

        # Manifest JSONL roundtrip
        with tempfile.TemporaryDirectory() as tmp:
            mpath = os.path.join(tmp, 'mix_manifest.jsonl')
            write_manifest(manifest, mpath)
            loaded = read_manifest(mpath)
            self.assertEqual(len(loaded), len(manifest))
            self.assertEqual(loaded[0]['key'], manifest[0]['key'])

    def test_resumable_audiovae2_and_mel_shards_compatible_with_lab_v4_codec(self) -> None:
        from exp.lab_v4_codec import Clips

        cfg = PrepConfig(edge_pad_ms=80.0, min_snr_db=10.0)
        leak = build_leak_check(freya_texts=['yasak kıyaslama cümlesi budur kesinlikle'], antalia_texts=[])
        det = TTSContaminationDetector(threshold=0.5, scorer=lambda w, sr: 0.1)

        texts = [
            'Bugün 02.09.2024 günü buluştuk.',
            'Saat 14:30 gibi dışarı çıkalım.',
            "TRT'nin programı saat 15:00'te.",
            "2024'te 250 TL tuttu.",
            'Biraz yavaş konuşup nefes alalım.',
            'yasak kıyaslama cümlesi budur kesinlikle',  # must be leak-rejected
        ]
        clips = []
        for i, txt in enumerate(texts):
            wav = np.concatenate([
                make_silence(0.3, SR),
                make_voice(1.2, SR, f0=115.0 if i % 2 == 0 else 215.0, seed=i),
                make_silence(0.35, SR, seed=i + 100),
                make_voice(1.2, SR, f0=115.0 if i % 2 == 0 else 215.0, seed=i + 200),
                make_silence(0.3, SR),
            ])
            clips.append(RawClip(
                key=f'alania_captions:c{i}',
                audio=wav,
                sr=SR,
                text=txt,
                source='alania_captions',
                licence='CC-BY-3.0',
                kind='real',
                meta={'bandwidth': 24000, 'environment': 'studio'},
            ))

        with tempfile.TemporaryDirectory() as tmp:
            # 1. AudioVAE2 .npz shards + resume test
            vae_dir = os.path.join(tmp, 'audiovae2')
            b1 = V4ShardBuilder(
                vae_dir, feat='audiovae2', fmt='npz', prefix='mix',
                encoder=FakeAudioVAE2Encoder(), per_shard=2, batch_size=2,
            )
            # Ingest first 3 clips, flush, then simulate restart on all 6 clips
            s1 = b1.ingest_clips(clips[:3], cfg, leak, detector=det)
            self.assertEqual(s1['clips'], 3)

            b2 = V4ShardBuilder(
                vae_dir, feat='audiovae2', fmt='npz', prefix='mix',
                encoder=FakeAudioVAE2Encoder(), per_shard=2, batch_size=2,
            )
            s2 = b2.ingest_clips(clips, cfg, leak, detector=det)
            self.assertEqual(s2['clips'], 5)  # 3 resumed + 2 new; 6th rejected as benchmark_leak
            self.assertEqual(s2['rejected'].get('benchmark_leak'), 1)
            self.assertGreaterEqual(len(s2['shards']), 2)

            # Verify direct compatibility with exp/lab_v4_codec.py Clips loader!
            loaded_clips = Clips(s2['shards'])
            self.assertEqual(len(loaded_clips.lens), 5)
            self.assertEqual(loaded_clips.feat.shape[1], VAE_DIM)
            self.assertEqual(loaded_clips.feat.dtype, np.float16)

            # Verify sidecar JSONL contains all naturalness metadata fields
            metas = []
            for sp in s2['shards']:
                with open(sp[:-4] + '.jsonl', encoding='utf-8') as f:
                    metas.extend(json.loads(line) for line in f)
            self.assertEqual(len(metas), 5)
            required_keys = {'pause_count', 'pause_s', 'chars_per_s', 'snr_db', 'bw_hz', 'source', 'style_tags', 'licence'}
            for m in metas:
                self.assertTrue(required_keys <= set(m.keys()), set(m.keys()))
                self.assertGreaterEqual(m['pause_count'], 1)
                self.assertEqual(m['feat_dim'], VAE_DIM)

            # 2. Mel .pt cache mode test
            import torch
            mel_dir = os.path.join(tmp, 'mel_pt')
            bm = V4ShardBuilder(
                mel_dir, feat='mel', fmt='pt', prefix='mel',
                encoder=FakeMelEncoder(), per_shard=10, batch_size=4,
            )
            sm = bm.ingest_clips(clips[:2], cfg, leak, detector=det)
            self.assertEqual(sm['clips'], 2)
            self.assertEqual(len(sm['shards']), 1)
            pt_obj = torch.load(sm['shards'][0], map_location='cpu', weights_only=False)
            self.assertEqual(pt_obj['feat'].shape[1], MEL_DIM)
            self.assertEqual(len(pt_obj['lens']), 2)
            self.assertEqual(pt_obj['feat_kind'], 'mel')


if __name__ == '__main__':
    unittest.main()
