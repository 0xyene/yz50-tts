"""11-band spectral timbre gate (Antalia-1 report, section 5.5): does a voice have the colour of the real speaker?

Speaker embeddings listen mostly to prosody and miss a wrong timbre. The long-term spectrum does not: take the level of a clip
in 11 frequency bands, remove the overall loudness, and compare with the mean and spread of the speaker's real recordings.

  ref = fit_speaker_profile([(wav, sr), ...])        # (mean, std), 11 numbers each
  timbre_z(wav, sr, ref)                             # z_score, band_err_db, max_err_band, max_err_db

z_score is the root mean square of the band z-scores: about 1 for another clip of the same speaker. With it Alperen's 8 held-out
readings score 1.15 and their AudioVAE2 round trips 1.24, the numbers of the project's codec comparison (1.16 and 1.24).
Any sample rate works. A band that ends above half the sample rate cannot be measured (16 kHz audio has no 6.8-12 kHz bands): it
is NaN in the profile, and both sides are then levelled again over the bands they share.
"""
import glob
import os

import numpy as np

EDGES = (0, 200, 400, 700, 1000, 1500, 2200, 3200, 4700, 6800, 10000, 12000)          # Hz
N_BANDS = len(EDGES) - 1
FLOOR = 1e-10                    # -100 dB below the whole clip: an empty band is very low, not minus infinity
MIN_STD = 0.5                    # dB; a spread from very few clips must not blow up z


def band_name(i):
    k = lambda f: f'{f / 1000:g}'
    return f'{k(EDGES[i])}-{k(EDGES[i + 1])} kHz'


def band_profile_db(wav, sr):
    """Level of the 11 bands in dB, mean over the measured bands = 0 -> (11,) float64. Loudness has no influence."""
    x = np.asarray(wav, np.float64)
    if x.ndim != 1 or not len(x):
        raise ValueError('band_profile_db takes non-empty mono audio')
    x = x - x.mean()                                                                    # an offset would be a step where the padding starts
    n = int(round(sr * 2048 / 24000)) // 2 * 2                                          # the same 85 ms window at every rate
    hop = n // 2
    x = np.pad(x, (0, max(0, n - len(x))))
    x = np.pad(x, (0, -(len(x) - n) % hop))
    win, bins = np.hanning(n), np.fft.rfftfreq(n, 1 / sr)
    power, starts = np.zeros(len(bins)), np.arange(0, len(x) - n + 1, hop)
    for i in range(0, len(starts), 256):
        frames = np.stack([x[s:s + n] for s in starts[i:i + 256]])
        power += (np.abs(np.fft.rfft((frames - frames.mean(1, keepdims=True)) * win)) ** 2).sum(0)
    out = np.full(N_BANDS, np.nan)
    total = power.sum()
    for i, (lo, hi) in enumerate(zip(EDGES, EDGES[1:])):
        if hi <= sr / 2:
            band = power[(bins >= lo) & (bins < hi)].mean()
            out[i] = 10 * np.log10(band / total + FLOOR) if total > 0 else 0.0
    return out - np.nanmean(out)


def fit_speaker_profile(wavs_and_srs):
    """[(wav, sr), ...] of real recordings -> (mean (11,), std (11,)). A band no clip can measure stays NaN."""
    p = np.stack([band_profile_db(w, sr) for w, sr in wavs_and_srs])
    seen = ~np.isnan(p).all(0)
    mean, std = np.full(N_BANDS, np.nan), np.full(N_BANDS, np.nan)
    mean[seen], std[seen] = np.nanmean(p[:, seen], 0), np.maximum(np.nanstd(p[:, seen], 0), MIN_STD)
    return mean, std


def compare_profile(p, ref_profile):
    """A band profile against (mean, std) -> dict(z_score, band_err_db (11 floats, NaN = not measured), max_err_band, max_err_db)."""
    mean, std = (np.asarray(a, np.float64) for a in ref_profile)
    p, both = np.asarray(p, np.float64), ~np.isnan(p) & ~np.isnan(mean)
    err = np.full(N_BANDS, np.nan)
    err[both] = (p[both] - p[both].mean()) - (mean[both] - mean[both].mean())
    k = int(np.nanargmax(np.abs(err)))
    return dict(z_score=float(np.sqrt(np.mean((err[both] / std[both]) ** 2))), band_err_db=[float(e) for e in err],
                max_err_band=band_name(k), max_err_db=float(err[k]))


def timbre_z(wav, sr, ref_profile):
    """One clip against the speaker. max_err_db is signed: + means too loud in max_err_band."""
    return compare_profile(band_profile_db(wav, sr), ref_profile)


def load_reference(folder, limit=300, skip=()):
    """fit_speaker_profile over the wavs of a folder (evenly spread, at most `limit`); None if it holds none. skip: file stems."""
    import soundfile as sf
    paths = [p for p in sorted(glob.glob(os.path.join(os.path.expanduser(folder), '*.wav')))
             if os.path.splitext(os.path.basename(p))[0] not in skip]
    if not paths:
        return None
    paths = [paths[i] for i in sorted({int(i) for i in np.linspace(0, len(paths) - 1, min(limit, len(paths)))})]
    clips = (sf.read(p, dtype='float32', always_2d=True) for p in paths)
    return fit_speaker_profile((x.mean(1), sr) for x, sr in clips)


def average(rows):
    """timbre_z results of many clips -> dict(timbre_z = mean z_score, timbre_band, timbre_db = the largest error of the mean
    spectrum: single clips differ by several dB from their words alone, a real colouring stays in the mean)."""
    err = np.array([r['band_err_db'] for r in rows], np.float64)
    seen = ~np.isnan(err).all(0)
    mean = np.full(N_BANDS, np.nan)
    mean[seen] = np.nanmean(err[:, seen], 0)
    k = int(np.nanargmax(np.abs(mean)))
    return dict(timbre_z=float(np.mean([r['z_score'] for r in rows])), timbre_band=band_name(k), timbre_db=float(mean[k]))
