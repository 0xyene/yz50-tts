"""Codec ceiling vs Mel ceiling, on a Mac CPU, no training.

How good can a TTS model's output possibly sound, given what it predicts? Each held-out reading of Alperen (the 8 texts
exp/naturalness.py uses, never seen in fine-tuning) goes through every audio representation and back:

  real         the recording
  mimi8/16/32  Mimi with 8 (v1-v3), 16 (DualARMimi16) and all 32 codebooks
  vocos        24 kHz 100-bin log-Mel (what ARFlowTTS / MMDiTFlowTTS predict) -> Vocos mel-24khz. Uses the `vocos`
               package if installed, else exp/mel_vocoder.VocosLite (same pretrained weights, pure PyTorch)
  griffinlim   the same Mel -> Griffin-Lim (no vocoder weights: a lower bound)

and is scored the way the project scores models: faster-whisper CER/WER after the Freya 8 kHz round trip, WavLM
x-vector similarity (to the same clip's recording, and to a centroid of 24 other readings), prosody (pitch spread and
movement in semitones, F0 error vs the recording), log-Mel L1 vs the recording, and UTMOS when it loads.

  python3 exp/codec_vs_mel_ceiling.py                     # defaults: ~/yz50-tts-runs/nat/me_raw, writes exp/codec_ceiling_s3.json
  python3 exp/codec_vs_mel_ceiling.py --vocoder vocos     # on Colab after `pip install vocos`
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import torch
import torch.nn.functional as F
import librosa
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lab                                            # noqa: E402  (text normalisation, Freya transcription protocol)
from naturalness import prosody                       # noqa: E402
from mel_vocoder import MelSpec, Vocoder, SR, MEL_FPS, N_MELS  # noqa: E402

# exp/naturalness.py's held-out readings: the first 8 sentences of me_read/val.npz
HELD_OUT = [
    'şimdi bir çözüm sunayım, lütfen bekleyin.',
    'hoş geldin, ne istiyorsun?',
    "mastercard'la ödeme yapmak gerçekten keyifli!",
    'memnuniyet anketi soruları nasıl olmalı?',
    'maksadın hâsıl olması için bir imkanın bulunması lazımdır.',
    "güvenilirlik ile ilgili blockchain'de ilk akla takılan soru kişilerin kendi gizliliği oluyor.",
    "batman'da doğan biri, fethiye'ye taşındı mı?",
    'şu anda on bir otuzdan sonra ilaç verilmemeli.',
]
MIMI_FPS, MIMI_BITS = 12.5, 11                         # 2048-entry codebooks


def f0_semitones(w):
    f0, voiced, _ = librosa.pyin(w.astype(np.float32), fmin=60, fmax=400, sr=SR, frame_length=1024, hop_length=240)
    return np.where(voiced, f0, np.nan)


def f0_rmse_st(ref_f0, f0):
    n = min(len(ref_f0), len(f0))
    a, b = ref_f0[:n], f0[:n]
    ok = ~np.isnan(a) & ~np.isnan(b)
    if ok.sum() < 10:
        return float('nan')
    return float(np.sqrt(np.mean((12 * np.log2(b[ok] / a[ok])) ** 2)))


class Judges:
    def __init__(self, whisper, device='cpu'):
        from faster_whisper import WhisperModel
        from transformers import AutoFeatureExtractor, WavLMForXVector
        self.asr = WhisperModel(whisper, device=device, compute_type='int8')
        self.fe = AutoFeatureExtractor.from_pretrained('microsoft/wavlm-base-plus-sv')
        self.sv = WavLMForXVector.from_pretrained('microsoft/wavlm-base-plus-sv').eval()
        try:
            self.utmos = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True).eval()
        except Exception as e:                        # offline / hub unavailable: score without it
            print('UTMOS unavailable:', repr(e)[:150]); self.utmos = None

    def transcribe(self, w):
        from scipy.signal import resample_poly
        a16 = resample_poly(resample_poly(w.astype(np.float32), 1, 3), 2, 1).astype(np.float32)   # 24k -> 8k -> 16k
        segs, _ = self.asr.transcribe(a16, language='tr', beam_size=5, condition_on_previous_text=False)
        return ' '.join(s.text for s in segs).strip()

    @torch.no_grad()
    def embed(self, w):
        from scipy.signal import resample_poly
        x = self.fe(resample_poly(w, 2, 3).astype(np.float32), sampling_rate=16000, return_tensors='pt')
        return F.normalize(self.sv(**x).embeddings[0], dim=-1)

    @torch.no_grad()
    def mos(self, w):
        if self.utmos is None:
            return float('nan')
        from scipy.signal import resample_poly
        return float(self.utmos(torch.tensor(resample_poly(w, 2, 3).astype(np.float32))[None], 16000))


KEYS = ['cer', 'wer', 'sim_pair', 'sim_centroid', 'logmel_l1', 'f0_rmse_st', 'pitch_sd_st', 'pitch_move_st',
        'pitch_range_st', 'utmos']


def summarize(rows):
    """Per-condition means (+ corpus CER/WER, and the median F0 error: a single pitch-tracker octave slip can
    dominate the mean)."""
    from jiwer import wer, cer
    summary = {}
    for name in dict.fromkeys(r['cond'] for r in rows):
        rs = [r for r in rows if r['cond'] == name]
        s = {k: float(np.nanmean([np.nan if r[k] is None else r[k] for r in rs])) for k in KEYS}
        s['f0_rmse_st_median'] = float(np.nanmedian([r['f0_rmse_st'] for r in rs]))
        refs, hyps = [r['ref'] for r in rs], [r['hyp'] for r in rs]
        s['cer_corpus'], s['wer_corpus'] = float(cer(refs, hyps)), float(wer(refs, hyps))
        summary[name] = s
    return summary


def print_table(summary):
    keys = ['cer_corpus', 'wer_corpus', 'sim_pair', 'sim_centroid', 'logmel_l1', 'f0_rmse_st_median', 'pitch_sd_st',
            'pitch_move_st', 'utmos']
    print(f"\n{'condition':11s} " + ' '.join(f'{k[:13]:>13s}' for k in keys))
    for name, s in summary.items():
        print(f'{name:11s} ' + ' '.join(f'{s[k]:13.3f}' for k in keys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=os.path.expanduser('~/yz50-tts-runs/nat/me_raw'))
    ap.add_argument('--out', default=os.path.join(HERE, 'codec_ceiling_s3.json'))
    ap.add_argument('--wav_out', default='/tmp/codec_ceiling_wavs', help='round-trip audio (kept out of the repo)')
    ap.add_argument('--vocoder', default='auto', help='auto | vocos | vocos_lite')
    ap.add_argument('--whisper', default='large-v3-turbo')
    ap.add_argument('--n_ref', type=int, default=24, help='other readings for the voice centroid')
    ap.add_argument('--summarize_only', action='store_true', help='rebuild the summary of an existing --out from its rows')
    a = ap.parse_args()
    if a.summarize_only:
        report = json.load(open(a.out))
        report['summary'] = summarize(report['rows'])
        json.dump(report, open(a.out, 'w'), ensure_ascii=False, indent=1)
        print_table(report['summary'])
        return
    torch.set_num_threads(os.cpu_count())
    os.makedirs(a.wav_out, exist_ok=True)
    t_start = time.time()

    meta = [json.loads(l) for l in open(f'{a.raw}/metadata.jsonl', encoding='utf-8')]
    by_text = {lab.norm_text(m['text']): m['id'] for m in meta}
    ids = [by_text[lab.norm_text(t)] for t in HELD_OUT]
    load = lambda rid: librosa.load(f'{a.raw}/{rid}.wav', sr=SR)[0][:12 * SR].astype(np.float32)

    from transformers import MimiModel
    mimi = MimiModel.from_pretrained('kyutai/mimi').eval()
    melspec = MelSpec()
    vocos = Vocoder(a.vocoder)
    glim = Vocoder('griffinlim')
    print(f'vocoder: {vocos.kind}' + (f' (fell back: {vocos.errors})' if vocos.errors else ''), flush=True)

    def mimi_rt(w, k):
        with torch.no_grad():
            c = mimi.encode(torch.tensor(w)[None, None], num_quantizers=k).audio_codes
            return mimi.decode(c).audio_values[0, 0].numpy()[:len(w)]

    conds = {
        'real': lambda w: w,
        'mimi8': lambda w: mimi_rt(w, 8),
        'mimi16': lambda w: mimi_rt(w, 16),
        'mimi32': lambda w: mimi_rt(w, 32),
        'vocos': lambda w: vocos(melspec(torch.tensor(w)))[:len(w)],
        'griffinlim': lambda w: glim(melspec(torch.tensor(w)))[:len(w)],
    }
    judges = Judges(a.whisper)
    others = [m['id'] for m in meta if m['id'] not in ids][:a.n_ref]
    centroid = F.normalize(torch.stack([judges.embed(load(r)) for r in others]).mean(0), dim=-1)
    print(f'judges ready ({time.time() - t_start:.0f}s)', flush=True)

    from jiwer import wer, cer
    rows = []
    for i, (rid, text) in enumerate(zip(ids, HELD_OUT)):
        w = load(rid)
        ref_mel, ref_f0, ref_emb = melspec(torch.tensor(w)), f0_semitones(w), judges.embed(w)
        for name, fn in conds.items():
            y = np.asarray(fn(w), np.float32)
            sf.write(f'{a.wav_out}/{name}_{i}.wav', y, SR)
            hyp = lab.normalize_tr(judges.transcribe(y)) or '-'
            ref = lab.normalize_tr(text)
            m = melspec(torch.tensor(y)); n = min(len(m), len(ref_mel))
            emb = judges.embed(y)
            p = prosody(y)
            rows.append(dict(cond=name, i=i, id=rid, ref=ref, hyp=hyp, cer=cer(ref, hyp), wer=wer(ref, hyp),
                             sim_pair=float(emb @ ref_emb), sim_centroid=float(emb @ centroid),
                             logmel_l1=float((m[:n] - ref_mel[:n]).abs().mean()), f0_rmse_st=f0_rmse_st(ref_f0, f0_semitones(y)),
                             pitch_sd_st=p.get('pitch_sd_st'), pitch_move_st=p.get('pitch_move_st'),
                             pitch_range_st=p.get('pitch_range_st'), utmos=judges.mos(y)))
        print(f'clip {i + 1}/8 done ({time.time() - t_start:.0f}s)', flush=True)

    summary = summarize(rows)

    specs = {f'mimi{k}': dict(rate_hz=MIMI_FPS, values_per_frame=k, kind='discrete (2048 codes)',
                              bits_per_s=MIMI_FPS * k * MIMI_BITS, tokens_per_s=MIMI_FPS * k) for k in (8, 16, 32)}
    specs['mel'] = dict(rate_hz=MEL_FPS, values_per_frame=N_MELS, kind='continuous natural-log Mel (Vocos 24 kHz)',
                        n_fft=1024, hop=256, ar_patch=4, ar_steps_per_s=MEL_FPS / 4, floats_per_s=MEL_FPS * N_MELS)
    report = dict(
        setup=dict(clips=ids, texts=HELD_OUT, asr=f'faster-whisper {a.whisper} int8, 24k->8k->16k (Freya protocol)',
                   speaker='microsoft/wavlm-base-plus-sv x-vector cosine', vocoder=vocos.kind,
                   vocoder_fallbacks=vocos.errors, utmos=judges.utmos is not None, seconds=round(time.time() - t_start)),
        colab_vocos_command='pip install vocos && python exp/codec_vs_mel_ceiling.py --vocoder vocos --raw <me_raw>',
        specs=specs, summary=summary, rows=rows)
    json.dump(report, open(a.out, 'w'), ensure_ascii=False, indent=1)

    print_table(summary)
    print('saved', a.out)


if __name__ == '__main__':
    main()
