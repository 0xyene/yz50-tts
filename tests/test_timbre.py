"""exp/timbre.py, the 11-band spectrum check:  python3 -m unittest tests/test_timbre.py"""
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'exp'))
import bench  # noqa: E402
import lab  # noqa: E402
import timbre as T  # noqa: E402
from audiovae2 import resample  # noqa: E402


def voice(seed, sr=48000, seconds=4.0, gain=None):
    """Noise with a falling, speech-like spectrum that differs a little from clip to clip. gain: (band, dB) = a coloured voice."""
    r = np.random.default_rng(seed)
    n = int(sr * seconds)
    f = np.fft.rfftfreq(n, 1 / sr)
    db = -12 * np.log2(1 + f / 500)
    for lo, hi in zip(T.EDGES, T.EDGES[1:]):
        db[(f >= lo) & (f < hi)] += r.normal(0, 1.0)
    if gain:
        db[(f >= T.EDGES[gain[0]]) & (f < T.EDGES[gain[0] + 1])] += gain[1]
    x = np.fft.irfft(np.fft.rfft(r.standard_normal(n)) * 10 ** (db / 20), n)
    return (0.1 * x / x.std()).astype(np.float32)


class TestProfile(unittest.TestCase):
    def test_bands(self):
        self.assertEqual(T.EDGES, (0, 200, 400, 700, 1000, 1500, 2200, 3200, 4700, 6800, 10000, 12000))
        p = T.band_profile_db(voice(0), 48000)
        self.assertEqual(p.shape, (11,))
        self.assertTrue(np.isfinite(p).all())
        self.assertAlmostEqual(p.mean(), 0.0, places=9)
        self.assertEqual((T.band_name(0), T.band_name(8)), ('0-0.2 kHz', '4.7-6.8 kHz'))

    def test_a_tone_lands_in_its_band(self):
        for sr in (16000, 24000, 48000):
            for k in range(9 if sr == 16000 else 11):
                f = (T.EDGES[k] + T.EDGES[k + 1]) / 2
                p = T.band_profile_db(np.sin(2 * np.pi * f * np.arange(sr) / sr), sr)
                self.assertEqual(int(np.nanargmax(p)), k, (sr, f))

    def test_loudness_and_length_do_not_matter(self):
        x = voice(0)
        p = T.band_profile_db(x, 48000)
        self.assertTrue(np.allclose(p, T.band_profile_db(0.05 * x + 0.02, 48000), atol=1e-3))            # a constant offset neither
        self.assertTrue(np.allclose(p, T.band_profile_db(np.tile(x, 2), 48000), atol=0.3))

    def test_sample_rates_agree(self):
        x = voice(0)
        p48 = T.band_profile_db(x, 48000)
        p24, p16 = (T.band_profile_db(resample(x, 48000, sr), sr) for sr in (24000, 16000))
        self.assertTrue(np.allclose(p48[:10] - p48[:10].mean(), p24[:10] - p24[:10].mean(), atol=0.3))
        self.assertTrue(np.isnan(p16[9:]).all() and np.isfinite(p16[:9]).all())                          # 16 kHz audio ends at 8 kHz
        self.assertTrue(np.allclose(p48[:9] - p48[:9].mean(), p16[:9], atol=0.3))

    def test_edge_cases(self):
        self.assertTrue(np.array_equal(T.band_profile_db(np.zeros(24000), 24000), np.zeros(11)))
        self.assertTrue(np.isfinite(T.band_profile_db(voice(0)[:100], 48000)).all())                     # shorter than one window
        for bad in (np.zeros(0), np.zeros((2, 500))):
            with self.assertRaises(ValueError):
                T.band_profile_db(bad, 24000)


class TestGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = T.fit_speaker_profile([(voice(i), 48000) for i in range(40)])

    def test_reference(self):
        mean, std = self.ref
        self.assertEqual((mean.shape, std.shape), ((11,), (11,)))
        self.assertTrue(((std > 0.6) & (std < 1.4)).all(), std)
        _, one = T.fit_speaker_profile([(voice(0), 48000)])
        self.assertTrue(np.array_equal(one, np.full(11, T.MIN_STD)))

    def test_same_voice_passes(self):
        z = [T.timbre_z(voice(100 + i), 48000, self.ref)['z_score'] for i in range(10)]
        self.assertLess(max(z), 1.8); self.assertAlmostEqual(np.mean(z), 1.0, delta=0.3)

    def test_finds_the_boosted_band(self):
        for band, db in ((8, 6.0), (7, -7.4), (2, 8.4)):                                                 # 4.7-6.8, 3.2-4.7, 0.4-0.7 kHz
            rows = [T.timbre_z(voice(200 + i, gain=(band, db)), 48000, self.ref) for i in range(6)]
            for r in rows:
                self.assertEqual(set(r), {'z_score', 'band_err_db', 'max_err_band', 'max_err_db'})
                self.assertEqual(r['max_err_band'], T.band_name(band))
                self.assertAlmostEqual(r['max_err_db'], db, delta=3.5)
                self.assertGreater(r['z_score'], 1.5)
            a = T.average(rows)
            self.assertEqual(a['timbre_band'], T.band_name(band))
            self.assertAlmostEqual(a['timbre_db'], db * 10 / 11, delta=1.2)                              # levelled over 11 bands

    def test_other_sample_rates(self):
        x = voice(300)
        want = T.timbre_z(x, 48000, self.ref)['z_score']
        low = T.timbre_z(resample(x, 48000, 16000), 16000, self.ref)
        self.assertAlmostEqual(low['z_score'], want, delta=0.5)
        self.assertEqual(np.isnan(low['band_err_db']).tolist(), [False] * 9 + [True] * 2)
        self.assertTrue(np.isfinite(T.average([low, low])['timbre_db']))

    def test_reference_folder(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(T.load_reference(d))
            for i in range(6):
                lab.save_wav(f'{d}/{i}.wav', resample(voice(i), 48000, 24000))
            a, b = T.load_reference(d), T.load_reference(d, limit=3)
            self.assertTrue(np.allclose(a[0][:10], self.ref[0][:10], atol=1.5))
            self.assertFalse(np.allclose(a[0], b[0]))


class TestBench(unittest.TestCase):
    def test_summary_and_table(self):
        ref = T.fit_speaker_profile([(voice(i, 24000), 24000) for i in range(10)])
        def row(i, **kw):
            return dict(idx=i, text='bir iki', ref='bir iki', hyp='bir iki', ref_legacy='bir iki', hyp_legacy='bir iki', word_err=0, words=2, sim=None,
                        utmos=None, frames=25, no_eos=False, gen_s=1.0, wav_s=2.0, **{k: None for k in bench.PROSODY}, **kw)
        s = bench.summarize([row(i, timbre=T.timbre_z(voice(50 + i, 24000, gain=(8, 8.0)), 24000, ref)) for i in range(3)])
        self.assertEqual(s['timbre_band'], '4.7-6.8 kHz')
        self.assertIn('| timbre_z |', bench.table(dict(x=dict(summary=s))))
        for old in (row(0), row(0, timbre=None)):                                                        # without --me_raw: as before
            s = bench.summarize([old])
            self.assertNotIn('timbre_z', s); self.assertNotIn('timbre_z', bench.table(dict(x=dict(summary=s))))

    def test_judge_scores_the_clip(self):
        with tempfile.TemporaryDirectory() as d:
            for i in range(4):
                lab.save_wav(f'{d}/{i}.wav', voice(i, 24000))
            j = object.__new__(bench.Judge)
            j.ref, j.utmos, j.timbre, j.hear = None, None, T.load_reference(d), lambda w: 'bir iki'
            out, = j.rows([(0, dict(text='bir iki'))], [(25, 0.1, voice(9, 24000))], 0)
        self.assertLess(out['timbre']['z_score'], 4)
        self.assertEqual(out['word_err'], 0)


if __name__ == '__main__':
    unittest.main()
