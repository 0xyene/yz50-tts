"""24 kHz log-Mel frontend and Mel->audio backends for the v4 flow models. Pure PyTorch (+ librosa only for Griffin-Lim).

The features are exactly what `charactr/vocos-mel-24khz` was trained on (torchaudio MelSpectrogram, n_fft 1024, hop 256,
100 HTK mel bins without area normalisation, magnitude (power 1), centred reflect padding, then log(clip(x, 1e-7))),
so a model trained on `MelSpec` output can be voiced by Vocos directly. 24000 / 256 = 93.75 frames per second.

Backends (`Vocoder(kind=...)`), all taking a (T, 100) or (B, T, 100) natural-log Mel:
  'vocos'      the `vocos` pip package (needs torchaudio; `pip install vocos` on Colab)
  'vocos_lite' the same pretrained weights run by the ~60-line re-implementation below (no torchaudio, no vocos package)
  'griffinlim' Griffin-Lim on the inverted Mel (no weights at all; a lower bound, sounds phasey)
  'auto'       first of the above that loads
Vocos is used strictly as a feature->audio backend (a standard pretrained vocoder), never as part of the TTS model.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR, N_FFT, HOP, N_MELS = 24000, 1024, 256, 100
MEL_FPS = SR / HOP                                   # 93.75 frames per second
VOCOS_REPO = 'charactr/vocos-mel-24khz'


def htk_mel_filterbank(sr=SR, n_fft=N_FFT, n_mels=N_MELS, f_min=0.0, f_max=None):
    """(n_fft//2+1, n_mels) triangular filters on the HTK mel scale, no normalisation (= torchaudio's defaults)."""
    f_max = f_max or sr / 2
    hz_to_mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
    m = torch.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2, dtype=torch.float64)
    f_pts = 700.0 * (10 ** (m / 2595.0) - 1.0)
    all_freqs = torch.linspace(0, sr // 2, n_fft // 2 + 1, dtype=torch.float64)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)                     # (n_freqs, n_mels + 2)
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    return torch.clamp(torch.minimum(down, up), min=0.0).float()


class MelSpec(nn.Module):
    """audio (B, N) or (N,) float in [-1, 1] at 24 kHz -> natural-log Mel (B, T, 100), T = N // 256 + 1."""

    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hann_window(N_FFT), persistent=False)
        self.register_buffer('fb', htk_mel_filterbank(), persistent=False)

    @torch.no_grad()
    def forward(self, audio):
        squeeze = audio.dim() == 1
        x = audio[None] if squeeze else audio
        spec = torch.stft(x.float(), N_FFT, HOP, N_FFT, self.window, center=True, pad_mode='reflect',
                          return_complex=True).abs()                         # (B, F, T), power 1
        mel = torch.log(torch.clamp(torch.einsum('bft,fm->btm', spec, self.fb), min=1e-7))
        return mel[0] if squeeze else mel


# ---------------------------------------------------------------- Vocos (pure-PyTorch re-implementation, same weights)
class _ConvNeXtBlock(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1, self.pwconv2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):                                                     # x: (B, C, T)
        y = self.norm(self.dwconv(x).transpose(1, 2))
        y = self.gamma * self.pwconv2(F.gelu(self.pwconv1(y)))
        return x + y.transpose(1, 2)


class _VocosBackbone(nn.Module):
    def __init__(self, n_mels=N_MELS, dim=512, hidden=1536, n_layers=8):
        super().__init__()
        self.embed = nn.Conv1d(n_mels, dim, 7, padding=3)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.convnext = nn.ModuleList([_ConvNeXtBlock(dim, hidden) for _ in range(n_layers)])
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, mel):                                                   # mel: (B, n_mels, T)
        x = self.norm(self.embed(mel).transpose(1, 2)).transpose(1, 2)
        for blk in self.convnext:
            x = blk(x)
        return self.final_layer_norm(x.transpose(1, 2))                       # (B, T, dim)


class _IstftHead(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.out = nn.Linear(dim, N_FFT + 2)
        self.register_buffer('window', torch.hann_window(N_FFT), persistent=False)

    def forward(self, x):
        mag, phase = self.out(x).transpose(1, 2).chunk(2, dim=1)
        spec = torch.clip(torch.exp(mag), max=1e2) * torch.exp(1j * phase)
        return torch.istft(spec, N_FFT, HOP, N_FFT, self.window, center=True)


class VocosLite(nn.Module):
    """`charactr/vocos-mel-24khz` without the vocos/torchaudio packages. Loads the official checkpoint strictly."""

    def __init__(self):
        super().__init__()
        self.backbone, self.head = _VocosBackbone(), _IstftHead()

    @classmethod
    def from_pretrained(cls, repo=VOCOS_REPO):
        from huggingface_hub import hf_hub_download
        sd = torch.load(hf_hub_download(repo, 'pytorch_model.bin'), map_location='cpu', weights_only=True)
        sd = {k: v for k, v in sd.items() if not k.startswith('feature_extractor.') and k != 'head.istft.window'}
        m = cls(); m.load_state_dict(sd, strict=True)
        return m.eval()

    @torch.no_grad()
    def forward(self, mel):                                                   # (B, T, 100) -> (B, N)
        return self.head(self.backbone(mel.transpose(1, 2)))


# ---------------------------------------------------------------- one entry point
class Vocoder:
    """Mel (T, 100) / (B, T, 100) natural-log -> float32 numpy audio at 24 kHz. `kind`: auto | vocos | vocos_lite | griffinlim."""

    def __init__(self, kind='auto', device='cpu', gl_iters=64):
        self.device, self.gl_iters, self.model = device, gl_iters, None
        errors = []
        for k in (['vocos', 'vocos_lite', 'griffinlim'] if kind == 'auto' else [kind]):
            try:
                if k == 'vocos':
                    from vocos import Vocos
                    self.model = Vocos.from_pretrained(VOCOS_REPO).to(device).eval()
                    self._decode = lambda m: self.model.decode(m.transpose(1, 2))
                elif k == 'vocos_lite':
                    self.model = VocosLite.from_pretrained().to(device)
                    self._decode = self.model
                elif k == 'griffinlim':
                    import librosa  # noqa: F401  (checked here so 'auto' fails over cleanly)
                    self._decode = self._griffin_lim
                self.kind = k
                break
            except Exception as e:                                            # missing package / no network
                errors.append(f'{k}: {type(e).__name__}: {e}'[:200])
        else:
            raise RuntimeError('no vocoder available: ' + ' | '.join(errors))
        self.errors = errors

    def _griffin_lim(self, mel):
        import librosa
        out = []
        for m in mel.float().cpu().numpy():
            out.append(librosa.feature.inverse.mel_to_audio(
                np.exp(m.T), sr=SR, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, power=1.0, htk=True, norm=None,
                n_iter=self.gl_iters, center=True, pad_mode='reflect'))
        n = max(len(a) for a in out)
        return torch.tensor(np.stack([np.pad(a, (0, n - len(a))) for a in out]))

    @torch.no_grad()
    def __call__(self, mel):
        mel = torch.as_tensor(mel, dtype=torch.float32)
        single = mel.dim() == 2
        audio = self._decode((mel[None] if single else mel).to(self.device))
        audio = audio.float().cpu().numpy()
        return audio[0] if single else audio
