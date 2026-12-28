"""AudioVAE2, the frozen audio codec of VoxCPM2, in plain PyTorch (no `voxcpm` package).

  16 kHz mono audio -> encoder (strides 2, 5, 8, 8 = 640 samples) -> 25 latent frames per second x 64 numbers
  latents -> decoder (strides 8, 6, 5, 2, 2, 2 = 1920 samples) -> 48 kHz audio

  vae = AudioVAE2.from_pretrained('cpu')
  z = vae.encode(wav, sr=24000)          # torch (T, 64), the posterior mean, no sampling
  y = vae.decode(z)                      # numpy float32 at 48 kHz, 1920 samples per frame

Weights: `openbmb/VoxCPM2/audiovae.pth` (Apache-2.0), loaded with strict=True. Used only as a feature <-> audio backend, like
Vocos for Mel: never trained here, never part of the TTS model.

Everything is causal (padding on the left only), so frame t depends on the audio up to its own end and clips of different length
can share a batch: the padding after a short clip does not change its frames. The encoder hears 16 kHz audio, so nothing above
8 kHz goes in; the decoder makes up the band from 8 to 24 kHz. The decoder was trained for several output rates and is told which one by a scale and a bias
per channel in front of each upsampling block (`RateCondition`); 48 kHz is the last of its four rate classes.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO, FILE = 'openbmb/VoxCPM2', 'audiovae.pth'
VAE_FPS, VAE_DIM, VAE_OUT_SR, VAE_IN_SR = 25.0, 64, 48000, 16000
ENC_STRIDES, DEC_STRIDES = (2, 5, 8, 8), (8, 6, 5, 2, 2, 2)
HOP_IN, HOP_OUT = math.prod(ENC_STRIDES), math.prod(DEC_STRIDES)          # 640 samples at 16 kHz, 1920 at 48 kHz


def resample(x, sr, to):
    """1-D float audio, polyphase resampling (anti-aliased)."""
    x = np.asarray(x, np.float32)
    if sr == to:
        return x
    from scipy.signal import resample_poly
    g = math.gcd(int(sr), int(to))
    return resample_poly(x, to // g, sr // g).astype(np.float32)


class _WeightNorm(nn.Module):
    """Convolution weights stored as direction v and length g per first index, the layout of the checkpoint."""

    def __init__(self, shape, n_out):
        super().__init__()
        self.weight_g = nn.Parameter(torch.ones(shape[0], 1, 1))
        self.weight_v = nn.Parameter(torch.randn(shape) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_out))
        self.register_buffer('fused', None, persistent=False)

    def weight(self):
        return self.weight_v * (self.weight_g / self.weight_v.norm(dim=(1, 2), keepdim=True)) if self.fused is None else self.fused

    def fuse(self):
        self.fused = self.weight().detach()


class CausalConv(_WeightNorm):
    def __init__(self, d_in, d_out, kernel, stride=1, dilation=1, groups=1):
        super().__init__((d_out, d_in // groups, kernel), d_out)
        self.stride, self.dilation, self.groups = stride, dilation, groups
        self.pad = dilation * (kernel - 1) + 1 - stride

    def forward(self, x):
        return F.conv1d(F.pad(x, (self.pad, 0)), self.weight(), self.bias, self.stride, 0, self.dilation, self.groups)


class CausalUpsample(_WeightNorm):
    """Transposed convolution, kernel = 2 x stride; the last `stride` samples would need the next frame and are cut."""

    def __init__(self, d_in, d_out, stride):
        super().__init__((d_in, d_out, 2 * stride), d_out)
        self.stride = stride

    def forward(self, x):
        return F.conv_transpose1d(x, self.weight(), self.bias, self.stride)[..., :-self.stride]


class Snake(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, dim, 1))

    def forward(self, x):
        return x + torch.sin(self.alpha * x) ** 2 / (self.alpha + 1e-9)


class ResidualUnit(nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        self.block = nn.Sequential(Snake(dim), CausalConv(dim, dim, 7, dilation=dilation, groups=dim), Snake(dim), CausalConv(dim, dim, 1))

    def forward(self, x):
        return x + self.block(x)


class EncoderBlock(nn.Module):
    def __init__(self, dim, stride):
        super().__init__()
        self.block = nn.Sequential(*[ResidualUnit(dim, d) for d in (1, 3, 9)], Snake(dim), CausalConv(dim, 2 * dim, 2 * stride, stride))

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, dim, stride):
        super().__init__()
        self.block = nn.Sequential(Snake(dim), CausalUpsample(dim, dim // 2, stride), *[ResidualUnit(dim // 2, d) for d in (1, 3, 9)])

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        blocks = [CausalConv(1, dim, 7)]
        for s in ENC_STRIDES:
            blocks.append(EncoderBlock(dim, s)); dim *= 2
        self.block = nn.Sequential(*blocks)
        self.fc_mu, self.fc_logvar = CausalConv(dim, VAE_DIM, 3), CausalConv(dim, VAE_DIM, 3)

    def forward(self, x):
        return self.fc_mu(self.block(x))                     # fc_logvar is only for training the VAE


class RateCondition(nn.Module):
    def __init__(self, dim, n_rates=4):
        super().__init__()
        self.scale_embed, self.bias_embed = nn.Embedding(n_rates, dim), nn.Embedding(n_rates, dim)

    def forward(self, x, rate_class):
        return x * self.scale_embed(rate_class)[..., None] + self.bias_embed(rate_class)[..., None]


class Decoder(nn.Module):
    def __init__(self, dim=2048):
        super().__init__()
        self.register_buffer('sr_bin_boundaries', torch.tensor([20000, 30000, 40000], dtype=torch.int32))
        layers, cond = [CausalConv(VAE_DIM, VAE_DIM, 7, groups=VAE_DIM), CausalConv(VAE_DIM, dim, 1)], {}
        for s in DEC_STRIDES:
            cond[str(len(layers))] = RateCondition(dim)
            layers.append(DecoderBlock(dim, s)); dim //= 2
        self.model = nn.Sequential(*layers, Snake(dim), CausalConv(dim, 1, 7), nn.Tanh())
        self.sr_cond_model = nn.ModuleDict(cond)

    def forward(self, z, sr=VAE_OUT_SR):
        rate = torch.bucketize(torch.full((z.shape[0],), sr, device=z.device, dtype=torch.int32), self.sr_bin_boundaries)
        for i, layer in enumerate(self.model):
            if str(i) in self.sr_cond_model:
                z = self.sr_cond_model[str(i)](z, rate)
            z = layer(z)
        return z


class AudioVAE2(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.decoder = Encoder(), Decoder()

    @classmethod
    def from_pretrained(cls, device='cpu', path=None):
        """path: a local audiovae.pth; default = the Hugging Face cache, downloaded when it is not there."""
        if path is None:
            from huggingface_hub import hf_hub_download
            try:
                path = hf_hub_download(REPO, FILE, local_files_only=True)
            except Exception:
                path = hf_hub_download(REPO, FILE)
        with torch.device('meta'):
            m = cls()
        m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['state_dict'], strict=True, assign=True)
        for x in m.modules():
            if isinstance(x, _WeightNorm):
                x.fuse()
        return m.requires_grad_(False).eval().to(device)

    @property
    def device(self):
        return self.encoder.fc_mu.bias.device

    @torch.no_grad()
    def encode_batch(self, wavs, sr=24000):
        """[1-D float audio at `sr`] -> [(T_i, 64) latents], T_i = ceil(seconds x 25). One padded batch, same result as one by one."""
        xs = [resample(torch.as_tensor(w).detach().cpu().numpy(), sr, VAE_IN_SR) for w in wavs]
        if any(x.ndim != 1 or not len(x) for x in xs):
            raise ValueError('encode takes non-empty mono audio, shape (N,)')
        n = [math.ceil(len(x) / HOP_IN) for x in xs]
        batch = torch.zeros(len(xs), 1, max(n) * HOP_IN)
        for b, x in enumerate(xs):
            batch[b, 0, :len(x)] = torch.from_numpy(x)
        with torch.autocast(self.device.type, enabled=False):
            z = self.encoder(batch.to(self.device)).transpose(1, 2)
        return [z[b, :k] for b, k in enumerate(n)]

    def encode(self, wav, sr=24000):
        """1-D float audio in [-1, 1] at `sr` -> (T, 64) latents at 25 frames per second."""
        return self.encode_batch([wav], sr)[0]

    @torch.no_grad()
    def decode(self, latents):
        """(T, 64) -> (1920 T,) or (B, T, 64) -> (B, 1920 T) float32 audio at 48 kHz."""
        z = torch.as_tensor(latents, dtype=torch.float32, device=self.device)
        if z.dim() not in (2, 3) or z.shape[-1] != VAE_DIM:
            raise ValueError(f'latents must be (T, {VAE_DIM}) or (B, T, {VAE_DIM}), not {tuple(z.shape)}')
        with torch.autocast(self.device.type, enabled=False):
            y = self.decoder((z[None] if z.dim() == 2 else z).transpose(1, 2))[:, 0].cpu().numpy()
        return y[0] if z.dim() == 2 else y
