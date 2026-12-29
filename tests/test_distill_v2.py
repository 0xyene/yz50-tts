"""Offline unit tests for Alperen Voice Distillation v2, MMS Short-Utterance Miner,
and Conversational Recording Kit.

Zero GPU, zero network downloads. Runs cleanly with both:
  python3 -m unittest discover -s tests -p "test_distill_v2.py" -v
  python3 -m pytest tests/test_distill_v2.py -v
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from exp import timbre as T  # noqa: E402
from pipeline import distill_v2 as D2  # noqa: E402
from pipeline import recording_script_alperen as RS  # noqa: E402
from pipeline import short_utterances as SU  # noqa: E402
from pipeline.core import LeakCheck, ME, SR, cer, level, median_f0, plain  # noqa: E402


# ---------------------------------------------------------------- synthetic audio helpers
def expressive_voice(
    sec: float,
    sr: int = 48000,
    f0_base: float = 120.0,
    pitch_mod_st: float = 3.5,
    seed: int = 0,
    gain_band: tuple[int, float] | None = None,
    pauses: list[tuple[float, float]] = (),
    noise: float = 0.0004,
) -> np.ndarray:
    """Synthetic speech-like buzz with controllable pitch variation, spectral tilt, and internal pauses."""
    r = np.random.default_rng(seed)
    n = int(round(sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    # Smooth expressive F0 contour (semitone modulation)
    st_curve = pitch_mod_st * (0.65 * np.sin(2 * np.pi * 1.1 * t + 0.3) + 0.35 * np.cos(2 * np.pi * 2.3 * t))
    f0_inst = f0_base * (2.0 ** (st_curve / 12.0))
    phase = 2 * np.pi * np.cumsum(f0_inst) / sr
    # Harmonic buzz up to 11.5 kHz with natural speech spectral slope
    x = np.zeros(n, dtype=np.float64)
    for k in range(1, 24):
        if k * f0_base < min(11500.0, sr * 0.48):
            x += np.sin(k * phase) / (k ** 1.15)
    # Add lightly shaped breath/fricative broadband floor so all 11 timbre bands are populated
    spec_n = r.standard_normal(n)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    tilt_db = -12.0 * np.log2(1.0 + freqs / 500.0)
    for lo, hi in zip(T.EDGES, T.EDGES[1:]):
        tilt_db[(freqs >= lo) & (freqs < hi)] += r.normal(0.0, 0.4)
    if gain_band is not None:
        b_idx, db_shift = gain_band
        tilt_db[(freqs >= T.EDGES[b_idx]) & (freqs < T.EDGES[b_idx + 1])] += db_shift
    colored = np.fft.irfft(np.fft.rfft(spec_n) * (10.0 ** (tilt_db / 20.0)), n)
    colored = colored / (colored.std() + 1e-9)

    # Combine harmonic voice + colored broadband spectrum; if gain_band is applied, filter combined signal too
    env = 0.65 + 0.35 * np.sin(2 * np.pi * 4.0 * t)
    sig = (0.65 * (x / (x.std() + 1e-9)) + 0.35 * colored) * env
    if gain_band is not None:
        b_idx, db_shift = gain_band
        g_curve = np.zeros_like(freqs)
        g_curve[(freqs >= T.EDGES[b_idx]) & (freqs < T.EDGES[b_idx + 1])] = db_shift
        sig = np.fft.irfft(np.fft.rfft(sig) * (10.0 ** (g_curve / 20.0)), n)

    sig = 0.12 * sig / (sig.std() + 1e-9) + noise * r.standard_normal(n)
    for p_start, p_dur in pauses:
        i0 = int(round(p_start * sr))
        i1 = int(round((p_start + p_dur) * sr))
        sig[max(0, i0):min(n, i1)] = 0.0002 * r.standard_normal(max(0, min(n, i1) - max(0, i0)))
    return sig.astype(np.float32)


def quiet(sec: float, sr: int = 48000) -> np.ndarray:
    return (0.0002 * np.random.default_rng(7).standard_normal(int(round(sec * sr)))).astype(np.float32)


class FakeSpeaker:
    def __call__(self, x: np.ndarray) -> np.ndarray:
        f = median_f0(x) or 400.0
        return np.array([math.cos(f / 100.0), math.sin(f / 100.0)], dtype=np.float32)


class FakeAudioVAE2:
    def encode_batch(self, wavs, sr=48000):
        out = []
        for w in wavs:
            t_frames = max(1, int(math.ceil((len(w) / sr) * 25.0)))
            out.append(np.ones((t_frames, 64), dtype=np.float32) * 0.25)
        return out


# ---------------------------------------------------------------- 1. Clip-start phantom-syllable gate
class TestClipStartGate(unittest.TestCase):
    def test_catches_o_initial_phantom_syllables_that_slip_whole_line_cer(self):
        # Long sentence (~115 chars) so replacing "Önce" with "Latte" gives whole-line CER <= 4.5% (< 5% old gate!)
        ref = "Önce biraz soluklanalım, sonra bütün toplantı planını masaya yatırıp tek tek ve sakince yeniden konuşuruz mutlaka."
        hyp_latte = "Latte biraz soluklanalım, sonra bütün toplantı planını masaya yatırıp tek tek ve sakince yeniden konuşuruz mutlaka."
        hyp_la = "La önce biraz soluklanalım, sonra bütün toplantı planını masaya yatırıp tek tek ve sakince yeniden konuşuruz mutlaka."
        hyp_consonant = "Tönce biraz soluklanalım, sonra bütün toplantı planını masaya yatırıp tek tek ve sakince yeniden konuşuruz mutlaka."

        # Verify these indeed slip under the old 5% whole-line CER gate!
        for hyp in (hyp_latte, hyp_la, hyp_consonant):
            self.assertLessEqual(cer(ref, hyp), 0.05, hyp)
            self.assertFalse(D2.clip_start_ok(ref, hyp), f"Should reject ö-initial phantom: {hyp}")
            m = D2.clip_start_metrics(ref, hyp)
            self.assertTrue(m['o_initial'])
            self.assertEqual(m['reason'], 'o_initial_phantom')

    def test_passes_clean_o_initial_and_turkish_spoken_forms(self):
        self.assertTrue(D2.clip_start_ok("Önce biraz düşünelim.", "Önce biraz düşünelim"))
        self.assertTrue(D2.clip_start_ok("Özellikle bugün hava çok güzel.", "özellikle bugün hava çok güzel"))
        self.assertTrue(D2.clip_start_ok("cehepe'de toplantı başladı.", "CHP'de toplantı başladı"))
        self.assertTrue(D2.clip_start_ok("Üçüncü kata çıkın lütfen.", "3. kata çıkın lütfen"))
        self.assertTrue(D2.clip_start_ok("Lig tv izle akşam.", "LigTV izle akşam"))

    def test_catches_non_o_clip_start_corruption(self):
        self.assertFalse(D2.clip_start_ok("Merhaba arkadaşlar bugün nasılsınız?", "Kedi arkadaşlar bugün nasılsınız"))
        self.assertFalse(D2.clip_start_ok("Bugün hava çok güzel.", ""))
        self.assertFalse(D2.clip_start_ok("Toplantı yarın başlıyor.", "lantı yarın başlıyor"))


# ---------------------------------------------------------------- 2. 11-band timbre_z gate
class TestTimbreZGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref_clips = [(expressive_voice(3.0, sr=48000, seed=i), 48000) for i in range(25)]
        cls.timbre_ref = T.fit_speaker_profile(cls.ref_clips)

    def test_clean_timbre_passes_and_colored_timbre_fails(self):
        text = "Bugün hava çok güzel ve dışarıda yürüyüş yapmak istiyorum."  # ~58 chars -> ~3.3 s at 17.5 cps
        good_wav = np.concatenate([quiet(0.2), expressive_voice(3.3, sr=48000, seed=101), quiet(0.2)])
        # Colored clone with +8 dB in 4.7-6.8 kHz (band 8, DiT artifact) and -8 dB in 3.2-4.7 kHz (band 7, v3 hole)
        dit_bad = np.concatenate([quiet(0.2), expressive_voice(3.3, sr=48000, seed=102, gain_band=(8, 8.0)), quiet(0.2)])
        v3_bad = np.concatenate([quiet(0.2), expressive_voice(3.3, sr=48000, seed=103, gain_band=(7, -8.5)), quiet(0.2)])

        asr = lambda _x: dict(text=text)
        res_good = D2.evaluate_take(good_wav, 48000, text, asr, self.timbre_ref)
        res_dit = D2.evaluate_take(dit_bad, 48000, text, asr, self.timbre_ref)
        res_v3 = D2.evaluate_take(v3_bad, 48000, text, asr, self.timbre_ref)

        self.assertTrue(res_good['ok'], res_good)
        self.assertLessEqual(res_good['timbre']['z_score'], D2.DEFAULT_MAX_TIMBRE_Z)

        self.assertFalse(res_dit['ok'])
        self.assertEqual(res_dit['reason'], 'timbre_z')
        self.assertGreater(res_dit['timbre']['z_score'], D2.DEFAULT_MAX_TIMBRE_Z)

        self.assertFalse(res_v3['ok'])
        self.assertEqual(res_v3['reason'], 'timbre_z')
        self.assertGreater(res_v3['timbre']['z_score'], D2.DEFAULT_MAX_TIMBRE_Z)


# ---------------------------------------------------------------- 3. Prosody & Natural-Pause gate
class TestProsodyAndPauseGate(unittest.TestCase):
    def test_pace_band_dead_pause_unvoiced_and_flat_pitch(self):
        text = "Bugün hava gerçekten çok güzel, akşam sahilde biraz yürüyelim."  # 62 chars
        # 62 chars / 3.5 s = 17.7 cps (right in Alperen's sweet spot)
        good_wav = expressive_voice(3.5, sr=24000, pitch_mod_st=3.2, seed=10, pauses=[(1.6, 0.25)])
        m_good = D2.measure_prosody(good_wav, 24000, text)
        ok, why = D2.prosody_gate(m_good, text)
        self.assertTrue(ok, (why, m_good))
        self.assertGreaterEqual(m_good['pauses'], 1)
        self.assertTrue(14.0 <= m_good['chars_per_s'] <= 19.8, m_good)

        # Too fast (> 19.8 cps): 62 chars / 2.6 s = 23.8 cps (like un-LoRA'd VoxCPM2)
        fast_wav = expressive_voice(2.6, sr=24000, pitch_mod_st=3.2, seed=11)
        ok_f, why_f = D2.prosody_gate(D2.measure_prosody(fast_wav, 24000, text), text)
        self.assertFalse(ok_f)
        self.assertEqual(why_f, 'too_fast')

        # Too slow (< 14.0 cps): 62 chars / 5.5 s = 11.3 cps
        slow_wav = expressive_voice(5.5, sr=24000, pitch_mod_st=3.2, seed=12)
        ok_s, why_s = D2.prosody_gate(D2.measure_prosody(slow_wav, 24000, text), text)
        self.assertFalse(ok_s)
        self.assertEqual(why_s, 'too_slow')

        # Dead pause (> 1.0 s)
        dead_wav = expressive_voice(4.0, sr=24000, pitch_mod_st=3.2, seed=13, pauses=[(1.2, 1.25)])
        ok_d, why_d = D2.prosody_gate(D2.measure_prosody(dead_wav, 24000, text), text)
        self.assertFalse(ok_d)
        self.assertEqual(why_d, 'dead_pause')

        # Unvoiced white noise
        rng = np.random.default_rng(99)
        unvoiced = (0.1 * rng.standard_normal(int(3.5 * 24000))).astype(np.float32)
        ok_u, why_u = D2.prosody_gate(D2.measure_prosody(unvoiced, 24000, text), text)
        self.assertFalse(ok_u)
        self.assertEqual(why_u, 'unvoiced')

        # Flat monotone pitch
        flat_wav = expressive_voice(3.5, sr=24000, pitch_mod_st=0.0, seed=14)
        ok_fl, why_fl = D2.prosody_gate(D2.measure_prosody(flat_wav, 24000, text), text)
        self.assertFalse(ok_fl)
        self.assertEqual(why_fl, 'flat_pitch')

    def test_multi_clause_requires_internal_pause_and_no_wsola(self):
        long_mc = "Aslında başta ben de pek emin değildim, ama birkaç örnek dinleyince farkı hemen anladım."
        self.assertTrue(D2.is_multi_clause(long_mc))
        self.assertGreaterEqual(len(long_mc), 70)

        # ~88 chars / 5.0 s = 17.6 cps, ZERO internal pause -> must fail with missing_pause!
        no_pause_wav = expressive_voice(5.0, sr=24000, pitch_mod_st=3.2, seed=20, pauses=[])
        ok0, why0 = D2.prosody_gate(D2.measure_prosody(no_pause_wav, 24000, long_mc), long_mc)
        self.assertFalse(ok0)
        self.assertEqual(why0, 'missing_pause')

        # Same duration & pace WITH a 260 ms natural internal pause -> passes!
        with_pause_wav = expressive_voice(5.0, sr=24000, pitch_mod_st=3.2, seed=20, pauses=[(2.2, 0.26)])
        ok1, why1 = D2.prosody_gate(D2.measure_prosody(with_pause_wav, 24000, long_mc), long_mc)
        self.assertTrue(ok1, why1)

        # Verify NO WSOLA / audiotsm in distill_v2
        self.assertFalse(hasattr(D2, 'slow_down'))
        with open(D2.__file__, encoding='utf-8') as f:
            src_code = f.read()
        self.assertNotIn('audiotsm', src_code)


# ---------------------------------------------------------------- 4. Best-of-K Naturalness-First & E2E loop
class TestBestOfKNaturalnessFirst(unittest.TestCase):
    def test_natural_4pct_wer_beats_robotic_0pct_wer_and_wer_is_flat(self):
        text = "Toplantı yarın sabah onda başlıyor, ama ben biraz geç kalabilirim; yine de haber veririm."
        # Passing candidate A: robotic 0% WER (higher timbre_z, flat pitch, fast pace, missing a pause)
        robotic_score_no_utmos = D2.naturalness_rank_score(
            timbre_z_score=1.32,
            wavlm_sim=0.94,
            prosody=dict(chars_per_s=19.6, pitch_sd_st=1.4, pauses=1),
            text=text,
            utmos=None,
        )
        # Passing candidate B: natural 4% WER (close timbre, authentic pitch & pace & pauses)
        natural_score_no_utmos = D2.naturalness_rank_score(
            timbre_z_score=1.08,
            wavlm_sim=0.96,
            prosody=dict(chars_per_s=17.6, pitch_sd_st=3.15, pauses=2),
            text=text,
            utmos=None,
        )
        self.assertGreater(natural_score_no_utmos, robotic_score_no_utmos)

        # Same with UTMOS included
        robotic_utmos = D2.naturalness_rank_score(
            timbre_z_score=1.32, wavlm_sim=0.94,
            prosody=dict(chars_per_s=19.6, pitch_sd_st=1.4, pauses=1), text=text, utmos=3.0,
        )
        natural_utmos = D2.naturalness_rank_score(
            timbre_z_score=1.08, wavlm_sim=0.96,
            prosody=dict(chars_per_s=17.6, pitch_sd_st=3.15, pauses=2), text=text, utmos=3.7,
        )
        self.assertGreater(natural_utmos, robotic_utmos)

        # Explicitly verify flatness inside the passing WER/CER band: select_best_of_k picks natural 4% WER take!
        robotic_take = dict(ok=True, wer=0.00, cer=0.00, rank_score=robotic_score_no_utmos, tag='robotic_0wer')
        natural_take = dict(ok=True, wer=0.04, cer=0.015, rank_score=natural_score_no_utmos, tag='natural_4wer')
        winner = D2.select_best_of_k([robotic_take, natural_take])
        self.assertIsNotNone(winner)
        self.assertEqual(winner['tag'], 'natural_4wer')

    def test_distill_v2_end_to_end_with_audiovae2_cache_and_resume(self):
        ref_clips = [(f'r{i}', 'gerçek cümle', level(expressive_voice(3.2, sr=48000, seed=i)), 48000) for i in range(16)]
        timbre_ref = T.fit_speaker_profile([(w, sr) for _, _, w, sr in ref_clips])

        # Long 20-word, 2-clause prompt so 1 subtle word slip = 5% WER (<= 6%) and < 2% CER (<= 3%)!
        p_good = (
            "Aslında başta ben de pek emin değildim, ama birkaç farklı kaydı dikkatle "
            "dinleyince, aradaki büyük farkı ben hemen o an anladım."
        )
        p_o_bug = (
            "Önce biraz sakinleşip soluklanalım, sonra bütün planı masaya yatırıp tek tek "
            "ve sakince yeniden konuşuruz mutlaka."
        )
        items = [
            dict(id='ok_1', text=p_good, cat='multi_clause'),
            dict(id='bad_o', text=p_o_bug, cat='multi_clause'),
        ]

        # Track calls per item; for ok_1:
        #   take 0: robotic 0% WER (passes gates, but slightly colored timbre, faster pace, flatter pitch, only 1 pause)
        #   take 1: natural ~5% WER ("farkı" -> "fark", authentic timbre, pace, pitch & 2 pauses) -> MUST WIN!
        #   take 2: rejected by timbre_z (+9 dB boost)
        # For bad_o: all 3 takes have ö-initial phantom syllable "Latte..." -> rejected!
        calls = {'ok_1': 0, 'bad_o': 0}
        last_take = {'text': ''}

        class FakeTeacher:
            def speak(self, text, ref, seed):
                key = 'ok_1' if 'Aslında' in text else 'bad_o'
                k = calls[key]
                calls[key] += 1
                if key == 'bad_o':
                    last_take['text'] = text.replace('Önce', 'Latte', 1)
                    w = expressive_voice(6.6, sr=48000, pitch_mod_st=3.1, seed=50 + k, pauses=[(2.2, 0.25)])
                    return np.concatenate([quiet(0.2), w, quiet(0.2)]), 48000
                if k == 0:
                    # Robotic 0% WER: passes hard gates, but faster (~19.2 cps), flatter pitch (~1.0 st), only 1 pause
                    last_take['text'] = text
                    w = expressive_voice(6.7, sr=48000, pitch_mod_st=1.0, seed=60, pauses=[(3.0, 0.20)])
                    return np.concatenate([quiet(0.2), w, quiet(0.2)]), 48000
                if k == 1:
                    # Natural ~5% WER, <2% CER ("farkı" -> "fark"), authentic Alperen timbre, pace (~17.7 cps), pitch & 2 pauses
                    last_take['text'] = text.replace('farkı', 'fark')
                    w = expressive_voice(7.2, sr=48000, pitch_mod_st=3.2, seed=60, pauses=[(2.4, 0.24), (4.8, 0.22)])
                    return np.concatenate([quiet(0.2), w, quiet(0.2)]), 48000
                # Take 2: bad spectral timbre
                last_take['text'] = text
                w = expressive_voice(7.1, sr=48000, pitch_mod_st=3.2, seed=62, gain_band=(8, 9.0), pauses=[(2.4, 0.24)])
                return np.concatenate([quiet(0.2), w, quiet(0.2)]), 48000

        with tempfile.TemporaryDirectory() as tmp:
            refs = D2.build_references(ref_clips, None, os.path.join(tmp, 'refs'), n=2, seconds=8.0)
            self.assertEqual(len(refs), 2)
            out_dir = os.path.join(tmp, 'out')
            writer = D2.DistillV2Writer(out_dir, out_sr=48000, vae=FakeAudioVAE2(), shard_clips=10, vae_batch=4)
            rep = D2.distill_v2(
                items,
                FakeTeacher(),
                refs,
                timbre_ref,
                asr=lambda _x: dict(text=last_take['text']),
                writer=writer,
                voice=None,
                k=3,
                log=lambda _m: None,
            )
            self.assertEqual(rep['kept'], 1)
            self.assertEqual(rep['rejected'], {'o_initial_phantom': 1})
            self.assertEqual(calls, {'ok_1': 3, 'bad_o': 3})

            with open(os.path.join(out_dir, 'metadata.jsonl'), encoding='utf-8') as f:
                meta_rows = [json.loads(l) for l in f]
            self.assertEqual(len(meta_rows), 1)
            row = meta_rows[0]
            self.assertEqual(row['id'], 'ok_1')
            self.assertEqual(row['sr'], 48000)
            self.assertEqual(row['speaker'], ME)
            self.assertEqual(row['k_tried'], 3)
            self.assertEqual(row['k_passed'], 2)
            # Natural ~5% WER take (take 1) MUST beat robotic 0% WER take (take 0)!
            self.assertEqual(row['picked_k'], 1, row)
            self.assertGreater(row['wer'], 0.0)
            self.assertTrue(os.path.exists(row['audio']))
            self.assertEqual(sf.info(row['audio']).samplerate, 48000)

            # Verify AudioVAE2 latent cache shard schema matches exp/lab_v4_codec.py
            shards = sorted(glob.glob(os.path.join(out_dir, 'audiovae2', 'distill_v2_*.npz')))
            self.assertEqual(len(shards), 1)
            self.assertTrue(os.path.exists(os.path.join(out_dir, 'audiovae2', 'distill_v2.complete')))
            with np.load(shards[0]) as z:
                self.assertTrue({'feat', 'lens', 'text', 'text_lens', 'speaker'} <= set(z.files))
                self.assertEqual(z['feat'].dtype, np.float16)
                self.assertEqual(z['feat'].shape[1], 64)
                self.assertEqual(int(z['lens'][0]), z['feat'].shape[0])

            # Resume check: re-running skips already kept & rejected keys
            writer2 = D2.DistillV2Writer(out_dir, out_sr=48000)
            D2.distill_v2(items, FakeTeacher(), refs, timbre_ref, asr=lambda _x: dict(text=''), writer=writer2, k=3, log=lambda _m: None)
            self.assertEqual(calls, {'ok_1': 3, 'bad_o': 3})
            self.assertEqual(D2.untried_v2(items, out_dir), [])


# ---------------------------------------------------------------- 5. Prompt selector & LoRA prep
class TestPromptSelectorAndLoRAPrep(unittest.TestCase):
    def test_stratified_selector_and_leak_check(self):
        freya_mock = ["Bugün hava çok güzel ve sıcak olacak."]
        antalia_mock = ["Yarın sabah dokuzda İstanbul havalimanında buluşuyoruz."]
        leak = D2.build_leak_check(
            val_texts=["Özel doğrulama cümlesi burada yer alıyor."],
            freya_texts=freya_mock,
            antalia_texts=antalia_mock,
            include_held_out=True,
        )
        rows = [
            # Leaked sentences (must be filtered out!)
            dict(id='leak_f', text="Bugün hava çok güzel ve sıcak olacak."),
            dict(id='leak_a', text="Yarın sabah dokuzda İstanbul havalimanında buluşuyoruz."),
            dict(id='leak_h', text="Şimdi bir çözüm sunayım, lütfen bekleyin."),
            # Clean stratified prompts covering all 6 strata
            dict(id='mc1', text="Uzun zamandır beklediğimiz yeni güncelleme geldi, ama önce bütün testleri dikkatle çalıştırmamız gerekiyor."),
            dict(id='mc2', text="Akşam işten erken çıkabilirsem uğrarım, birlikte kahve içip projenin son durumunu detaylıca konuşuruz."),
            dict(id='q1', text="Yarın öğleden sonra vakit ayırabilir misin, yoksa perşembe mi görüşelim?"),
            dict(id='q2', text="Bu yeni mikrofonun tınısı öncekine göre daha mı sıcak geliyor sence?"),
            dict(id='e1', text="İnanamıyorum, az önce ilk denemede hiçbir hata vermeden tertemiz çalıştı!"),
            dict(id='e2', text="Harika bir haber bu, o zaman yarın sabah kahveler benden olsun!"),
            dict(id='d1', text="Aslında bence bu yöntem çok daha doğal duruyor ya, vallahi beğendim."),
            dict(id='d2', text="Neyse şimdi fazla uzatmayalım, yarın sakin kafayla tekrar üzerinden geçeriz."),
            dict(id='n1', text="Toplantı on beş ekim iki bin yirmi altı tarihinde saat on dörtte başlayacak."),
            dict(id='n2', text="Fatura toplamı %25 indirimle birlikte 450 lira tuttu."),
            dict(id='s1', text="Tamam."),
            dict(id='s2', text="Bir dakika."),
        ]
        picked = D2.pick_conversational_prompts(rows, n=12, leak=leak, seed=42)
        picked_ids = {p['id'] for p in picked}
        self.assertNotIn('leak_f', picked_ids)
        self.assertNotIn('leak_a', picked_ids)
        self.assertNotIn('leak_h', picked_ids)
        strata = {p['cat'] for p in picked}
        self.assertEqual(strata, set(D2.STRATA_WEIGHTS.keys()))

    def test_prep_lora_v2_calibration_and_files(self):
        self.assertEqual(D2.calibrate_lora_steps(3.0), 200)
        self.assertEqual(D2.calibrate_lora_steps(15.5), 300)
        self.assertEqual(D2.calibrate_lora_steps(45.0), 400)
        self.assertEqual(D2.calibrate_lora_steps(15.5, override=250), 250)

        clips = [(f'c{i}', f'Deneme cümlesi {i}.', expressive_voice(2.0, sr=48000, seed=i), 48000) for i in range(6)]
        with tempfile.TemporaryDirectory() as tmp:
            info = D2.prep_lora_v2(clips, tmp, '/content/VoxCPM2')
            self.assertEqual(info['clips'], 6)
            self.assertEqual(info['rank'], 32)
            self.assertEqual(info['out_sr'], 48000)
            self.assertTrue(200 <= info['steps'] <= 400)
            with open(info['yaml'], encoding='utf-8') as f:
                yaml_txt = f.read()
            self.assertIn('out_sample_rate: 48000', yaml_txt)
            self.assertIn('r: 32, alpha: 32', yaml_txt)
            with open(info['manifest'], encoding='utf-8') as f:
                self.assertEqual(len(f.readlines()), 6)
            self.assertTrue(os.path.exists(info['script']))


# ---------------------------------------------------------------- 6. Turkish -> ASCII Romanizer & MMS Short Miner
class TestShortUtteranceMiner(unittest.TestCase):
    def test_turkish_to_ascii_romanizer(self):
        self.assertEqual(SU.romanize_tr_word('İSTANBUL'), 'istanbul')
        self.assertEqual(SU.romanize_tr_word('IŞIK'), 'isik')
        self.assertEqual(SU.romanize_tr_word('ÖĞRETMEN'), 'ogretmen')
        self.assertEqual(SU.romanize_tr_word('ÇİĞDEM'), 'cigdem')
        self.assertEqual(SU.romanize_tr_word('ŞÜKRÜ'), 'sukru')
        self.assertEqual(SU.romanize_tr_word('Hâlâ'), 'hala')
        # Decomposed capital I + combining dot above (NFD) -> 'i'
        self.assertEqual(SU.romanize_tr_word('I\u0307stanbul'), 'istanbul')

        words, rom = SU.tokenize_and_romanize_tr('Önce, biraz — "IŞIK" ve İstanbul!')
        self.assertEqual(words, ['Önce', 'biraz', 'IŞIK', 've', 'İstanbul'])
        self.assertEqual(rom, ['once', 'biraz', 'isik', 've', 'istanbul'])
        self.assertEqual(SU.romanize_tr('Çok güzel, teşekkürler!'), 'cok guzel tesekkurler')

    def test_mine_short_utterances_with_mock_aligner(self):
        sr = 48000
        # Utterance 1 (4.0 s): clean speech across 4 words with valid timestamps
        wav1 = expressive_voice(4.0, sr=sr, seed=1)
        text1 = 'Önce biraz bekle, tamam!'
        # Utterance 2 (3.0 s): contains a clipped segment and a silent segment and an eval-leaking word
        wav2 = expressive_voice(3.0, sr=sr, seed=2)
        wav2[int(0.1 * sr):int(0.8 * sr)] = 1.0  # clipped word 0
        wav2[int(1.0 * sr):int(1.8 * sr)] = 0.0  # silent word 1
        text2 = 'Kırpık sessiz yasaklı'

        def mock_aligner(_wav16k, words, rom_words):
            if words[0] == 'Önce':
                return [
                    SU.WordSpan('Önce', 'once', 0.20, 0.55, 0.92),      # 0.35s + 0.12s pad = 0.47s (valid)
                    SU.WordSpan('biraz', 'biraz', 0.58, 0.95, 0.88),    # 0.37s + 0.12s = 0.49s (valid)
                    SU.WordSpan('bekle', 'bekle', 0.98, 1.40, 0.30),    # low confidence (<0.45) -> rejected!
                    SU.WordSpan('tamam', 'tamam', 1.45, 3.20, 0.95),    # 1.75s (>1.60s) -> too_long!
                ]
            return [
                SU.WordSpan('Kırpık', 'kirpik', 0.15, 0.65, 0.95),      # clipped -> rejected!
                SU.WordSpan('sessiz', 'sessiz', 1.10, 1.60, 0.95),      # silent -> rejected!
                SU.WordSpan('yasaklı', 'yasakli', 2.00, 2.50, 0.95),    # eval leak -> rejected!
            ]

        leak = LeakCheck(['yasaklı'])
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, 'short_out')
            rep = SU.mine_short_utterances(
                [('u1', text1, wav1, sr), ('u2', text2, wav2, sr)],
                out_dir,
                mock_aligner,
                min_words=1,
                max_words=3,
                min_dur_s=0.35,
                max_dur_s=1.60,
                pad_ms=60.0,
                min_score=0.45,
                leak=leak,
            )
            # Valid spans from u1: "Önce", "biraz", "Önce biraz" (3 spans). All spans from u2 rejected!
            self.assertEqual(rep['spans_kept'], 3, rep)
            self.assertGreaterEqual(rep['rejected'].get('low_confidence', 0), 1)
            self.assertGreaterEqual(rep['rejected'].get('too_long', 0), 1)
            self.assertGreaterEqual(rep['rejected'].get('clipped', 0), 1)
            self.assertGreaterEqual(rep['rejected'].get('silent', 0), 1)
            self.assertGreaterEqual(rep['rejected'].get('eval_leak', 0), 1)

            with open(os.path.join(out_dir, 'metadata.jsonl'), encoding='utf-8') as f:
                rows = [json.loads(l) for l in f]
            texts = {r['text'] for r in rows}
            self.assertEqual(texts, {'Önce', 'biraz', 'Önce biraz'})
            for r in rows:
                self.assertTrue(0.35 <= r['dur_s'] <= 1.60)
                self.assertTrue(1 <= r['words'] <= 3)
                self.assertEqual(r['speaker'], ME)
                seg, seg_sr = sf.read(r['audio'], dtype='float32')
                self.assertEqual(seg_sr, sr)
                # Edge fade ensures smooth zero-crossing start/end (no click)
                self.assertLess(abs(float(seg[0])), 1e-4)
                self.assertLess(abs(float(seg[-1])), 1e-4)

    def test_mine_short_utterances_audiovae2_cache_and_cli_flag(self):
        # Verify CLI parser accepts --cache_audiovae2
        args = SU.build_parser().parse_args(['--in_dir', '/tmp/a', '--out', '/tmp/b', '--cache_audiovae2'])
        self.assertTrue(args.cache_audiovae2)

        # Mixed sample rates (48 kHz + 24 kHz) cached into <out>/audiovae2/short_utterances_0000.npz
        wav48 = expressive_voice(2.0, sr=48000, seed=31)
        wav24 = expressive_voice(2.0, sr=24000, seed=32)

        def mock_aligner(_wav16k, words, rom_words):
            return [
                SU.WordSpan(words[0], rom_words[0], 0.20, 0.60, 0.91),
                SU.WordSpan(words[1], rom_words[1], 0.65, 1.05, 0.89),
            ]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, 'short_vae')
            rep = SU.mine_short_utterances(
                [('u48', 'Tamam şimdi', wav48, 48000), ('u24', 'Bir dakika', wav24, 24000)],
                out_dir,
                mock_aligner,
                vae=FakeAudioVAE2(),
                shard_clips=10,
                vae_batch=4,
            )
            self.assertEqual(rep['spans_kept'], 6)
            self.assertEqual(rep['audiovae2_shards'], 1)
            shard_path = os.path.join(out_dir, 'audiovae2', 'short_utterances_0000.npz')
            self.assertTrue(os.path.exists(shard_path))
            self.assertTrue(os.path.exists(os.path.join(out_dir, 'audiovae2', 'short_utterances.complete')))
            with np.load(shard_path) as z:
                self.assertTrue({'feat', 'lens', 'text', 'text_lens', 'speaker'} <= set(z.files))
                self.assertEqual(z['feat'].dtype, np.float16)
                self.assertEqual(z['feat'].shape[1], 64)
                self.assertEqual(len(z['lens']), 6)
                self.assertEqual(int(z['lens'].sum()), z['feat'].shape[0])
                self.assertEqual(len(z['text_lens']), 6)
                self.assertEqual(int(z['text_lens'].sum()), len(z['text']))
                self.assertTrue(np.all(z['speaker'] == ME))


# ---------------------------------------------------------------- 7. Recording script & guide
class TestRecordingScriptAndGuide(unittest.TestCase):
    def test_section_counts_content_and_uniqueness(self):
        self.assertEqual(len(RS.SECTION_1_MONOLOGUES), 40)
        self.assertEqual(len(RS.SECTION_2_MULTI_CLAUSE), 60)
        self.assertEqual(len(RS.SECTION_3_SHORT_REPLIES), 50)
        self.assertEqual(len(RS.SECTION_4_NUMBERS_TECH), 30)
        self.assertEqual(len(RS.all_items()), 180)

        # At least 12 ö-initial sentences in Section 2
        o_initial = [r for r in RS.SECTION_2_MULTI_CLAUSE if plain(r['text']).startswith('ö')]
        self.assertGreaterEqual(len(o_initial), 12)

        # Every Section 3 reply is 1-3 words
        for r in RS.SECTION_3_SHORT_REPLIES:
            wc = len(plain(r['text']).split())
            self.assertTrue(1 <= wc <= 3, (r, wc))

        # No duplicate normalized scripted texts across Sections 2-4
        normed = [plain(r['text']) for r in RS.all_scripted_sentences()]
        self.assertEqual(len(normed), len(set(normed)))

    def test_leak_check_and_guide_sync(self):
        # Clean against HELD_OUT + mock Freya/Antalia
        ok, hits, _ = RS.verify_leak_free(
            extra_eval_texts=[],
            offline=True,
            freya_texts=["Tamamen alakasız bir freya değerlendirme cümlesi."],
            antalia_texts=["Antalia kıyaslama kümesinden bambaşka bir test örneği."],
        )
        self.assertTrue(ok, hits)
        self.assertEqual(hits, [])

        # Injecting one scripted sentence into extra_eval_texts MUST trigger a leak hit
        sample = RS.SECTION_2_MULTI_CLAUSE[0]['text']
        ok_bad, hits_bad, _ = RS.verify_leak_free(
            extra_eval_texts=[sample],
            offline=True,
            freya_texts=[],
            antalia_texts=[],
        )
        self.assertFalse(ok_bad)
        self.assertEqual(len(hits_bad), 1)
        self.assertEqual(hits_bad[0]['id'], RS.SECTION_2_MULTI_CLAUSE[0]['id'])

        # Recording guide exists, contains mic/room checklist, and is synced with script
        guide_path = os.path.join(ROOT, 'docs', 'ALPEREN_RECORDING_GUIDE.md')
        self.assertTrue(os.path.exists(guide_path))
        with open(guide_path, encoding='utf-8') as f:
            guide_txt = f.read()
        self.assertIn('Mic, Room & Session Consistency Checklist', guide_txt)
        self.assertIn('48 kHz', guide_txt)
        self.assertEqual(guide_txt, RS.render_recording_guide_markdown())


if __name__ == '__main__':
    unittest.main()
