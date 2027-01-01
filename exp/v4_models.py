"""v4 text-to-speech architectures, from scratch, pure PyTorch. No pretrained TTS weights anywhere.

Four models share one set of building blocks and one optimiser split:

  ARFlowTTS      causal AR backbone over 4-frame log-Mel patches (93.75 Hz / 4 = 23.4 patches per second), cross-attending
                 to a bidirectional Conformer text encoder; a small AdaLN-Zero DiT turns each backbone state into a Mel
                 patch with OT conditional flow matching; a stop head ends the utterance. Voice cloning = a real Mel
                 prefix fed to the backbone (continuation, no fine-tune). No Mimi.
  MMDiTFlowTTS   non-autoregressive: text encoder + total/per-char duration predictor + a cross-attention AdaLN-Zero DiT
                 that fills in the whole Mel by flow matching, F5-TTS / Voicebox style masked-span infilling (the unmasked
                 prompt Mel is the voice prompt). No Mimi.
  F5AlignedFlowTTS  MMDiTFlowTTS + the text laid out on the Mel timeline: every frame token also carries the encoder states
                 of the characters at its position (predicted relative durations), so a frame that is still pure noise
                 already knows where in the sentence it is.
  DualARMimi16   control: a frame-level causal trunk over 16 Mimi codebooks at 12.5 Hz with cross-attention to the
                 text encoder, plus a depth transformer over the 16 codes of a frame. Unlike lab.py's `best_frame` it
                 trains with text dropout (10%) and does real classifier-free guidance at sampling.

Building blocks: RMSNorm, RoPE, QK-norm, SwiGLU, value residual (ResFormer), cross-attention, AdaLN-Zero, OT-CFM with
logit-normal time sampling, sway sampling, Euler / midpoint ODE solvers and classifier-free guidance.

Opt-in upgrades (ModelConfig; all off by default, and off = the same parameters and the same computation as before):
  canon=True     Canon1d, a zero-initialised depthwise convolution on the input of every self-attention and MLP
  mhc_lanes=N    N parallel residual lanes through the main trunk, mixed by doubly stochastic matrices (LaneMix)
  ctc_weight=w   auxiliary character CTC loss on the trunk states (all but DualARMimi16)
  feat='audiovae2'  frozen AudioVAE2 latents (exp/audiovae2.py, 25 Hz x 64) instead of the 93.75 Hz x 100 log-Mel. The models only
                 see n_mels and patch; get_config picks 64 and 2 (12.5 AR steps per second) for it
  ctc_upsample=u ARFlowTTS: u CTC frames per patch, for patches slower than the characters (12.5 Hz against ~18 per second)
  shortcut=True  flow velocity also conditioned on the step size d, trained to agree with two half steps (Frans et al. 2024):
                 4-8 Euler steps are then enough
  use_mas=True   F5AlignedFlowTTS: character durations from monotonic alignment search instead of the clip's length alone
  backbone_text_drop=p  ARFlowTTS: hide the text from the whole backbone for a share p of the utterances; guidance then
                 compares h(text) with h(no text) instead of swapping the head's condition for a null vector
Canon, mHC and the shortcut branch start as the exact identity: a fresh model computes the same function as without them.
Prompt-consistency inference (`pci`, on by default) is a sampling option of the two DiT models' generate, not a config field.

Muon: every Linear that is a hidden matrix of a transformer/conformer block is built with `HiddenLinear`. Those, and only
those, go to Muon (`get_muon_param_groups`). Embeddings, input/output projections, heads, AdaLN modulation, timestep MLPs,
convolutions, norms, biases, lane-mixing parameters and scalar gates go to AdamW. NorMuon is a drop-in for Muon
(`build_optimizers(..., opt='normuon')`).

Presets: `small` (~35-45M, 15-minute A100 ablations), `large` (~250-300M, final pretrain), `tiny` (unit tests only).
"""
import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_MELS, MEL_PATCH = 100, 4
FEATS = {'mel': dict(n_mels=N_MELS, patch=MEL_PATCH), 'audiovae2': dict(n_mels=64, patch=2)}      # get_config's defaults
TEXT_VOCAB = 128            # lab.py's character ids (CHAR_BASE=16 + 57 chars) fit below 128; 0 = padding
N_SPEAKERS = 8              # lab.py tags: MALE=4, FEMALE=5, ME=6; 0 = unknown / dropped
MIMI_CB, MIMI_CODES = 16, 2048


# ==================================================================== configuration
@dataclass
class TextEncoderConfig:
    dim: int = 384
    n_layers: int = 4
    n_heads: int = 6
    conv_kernel: int = 7
    vocab: int = TEXT_VOCAB


@dataclass
class ModelConfig:
    kind: str = 'ar_flow'                  # ar_flow | mmdit_flow | f5_flow | dual_ar_mimi16
    text: TextEncoderConfig = field(default_factory=TextEncoderConfig)
    dim: int = 512                         # main trunk (AR backbone / DiT / temporal transformer)
    n_layers: int = 8
    n_heads: int = 8
    # ARFlowTTS: local flow head; DualARMimi16: depth transformer
    head_dim: int = 384
    head_layers: int = 4
    head_heads: int = 6
    n_mels: int = N_MELS
    patch: int = MEL_PATCH
    n_speakers: int = N_SPEAKERS
    n_codebooks: int = MIMI_CB
    max_len: int = 4096                    # RoPE table length (positions)
    value_residual: bool = True
    qk_norm: bool = True
    mlp_ratio: float = 8 / 3               # SwiGLU hidden = ratio * dim (rounded to 64): same params as a 4x GELU MLP
    cond_drop: float = 0.1                 # CFG dropout: c_t (ar_flow), text (the other models)
    prompt_drop: float = 0.3               # mmdit_flow, f5_flow: also hide the audio prompt
    sigma_min: float = 1e-5                # OT-CFM path width
    input_noise: float = 0.0               # ar_flow: Gaussian noise on teacher-forced patches (exposure bias)
    flow_repeats: int = 1                  # ar_flow: noise draws per backbone state per step (cheap: head only)
    stop_pos_weight: float = 10.0          # ar_flow: BCE weight on the one positive "last patch" label
    cb0_weight: float = 1.0                # dual_ar_mimi16: weight of Mimi's semantic codebook
    canon: bool = False                    # Canon1d before self-attention and MLP, in every block of the model
    mhc_lanes: int = 1                     # residual lanes of the main trunk (1 = plain residual stream)
    ctc_weight: float = 0.0                # all but dual_ar_mimi16: weight of the auxiliary character CTC loss
    backbone_text_drop: float = 0.0        # ar_flow: share of utterances whose text the backbone never sees (text CFG)
    feat: str = 'mel'                      # what the n_mels numbers per frame are: mel | audiovae2 (a label for the decoder)
    ctc_upsample: int = 1                  # ar_flow: CTC frames per patch
    shortcut: bool = False                 # flow models: step-size conditioning + self-consistency training
    use_mas: bool = False                  # f5_flow: durations from monotonic alignment search
    mas_tau: float = 0.1                   # use_mas: temperature of the frame-character similarity
    align_weight: float = 0.1              # use_mas: weight of the alignment loss


def config_to_dict(c: ModelConfig):
    return asdict(c)


def config_from_dict(d):
    d = dict(d)
    return ModelConfig(**{**d, 'text': TextEncoderConfig(**d['text'])})


def get_config(kind, preset='small', **overrides):
    """Named presets. Param counts (see tests): small ~35-45M, medium ~130-150M, large ~250-300M."""
    t_small, t_med, t_large = TextEncoderConfig(256, 4, 4), TextEncoderConfig(384, 6, 6), TextEncoderConfig(512, 6, 8)
    t_tiny = TextEncoderConfig(64, 1, 2)
    table = {   # exact counts in the comments (tests/test_v4_models.py checks the ranges)
        # 39.1M / 131.8M / 280.1M: backbone 6x512+head 4x384 | 10x768+6x512 | 12x1024+6x768
        ('ar_flow', 'small'): dict(text=t_small, dim=512, n_layers=6, n_heads=8, head_dim=384, head_layers=4, head_heads=6),
        ('ar_flow', 'medium'): dict(text=t_med, dim=768, n_layers=10, n_heads=12, head_dim=512, head_layers=6, head_heads=8),
        ('ar_flow', 'large'): dict(text=t_large, dim=1024, n_layers=12, n_heads=16, head_dim=768, head_layers=6, head_heads=12),
        # 38.4M / 138M / 292.9M: DiT 6x512 | 10x768 | 12x1024
        ('mmdit_flow', 'small'): dict(text=t_small, dim=512, n_layers=6, n_heads=8),
        ('mmdit_flow', 'medium'): dict(text=t_med, dim=768, n_layers=10, n_heads=12),
        ('mmdit_flow', 'large'): dict(text=t_large, dim=1024, n_layers=12, n_heads=16),
        # 38.5M / 138M / 293.5M: the same DiT, its input layer wider by the text dim
        ('f5_flow', 'small'): dict(text=t_small, dim=512, n_layers=6, n_heads=8),
        ('f5_flow', 'medium'): dict(text=t_med, dim=768, n_layers=10, n_heads=12),
        ('f5_flow', 'large'): dict(text=t_large, dim=1024, n_layers=12, n_heads=16),
        # 43.8M / 135M / 292.2M
        ('dual_ar_mimi16', 'small'): dict(text=t_small, dim=384, n_layers=6, n_heads=6, head_dim=192, head_layers=3, head_heads=3),
        ('dual_ar_mimi16', 'medium'): dict(text=t_med, dim=768, n_layers=8, n_heads=12, head_dim=384, head_layers=4, head_heads=6),
        ('dual_ar_mimi16', 'large'): dict(text=t_large, dim=1024, n_layers=12, n_heads=16, head_dim=512, head_layers=4, head_heads=8),
    }
    if overrides.get('feat', 'mel') != 'mel':                                # another feature space brings its own shape
        shape = dict(FEATS[overrides['feat']])
        if kind == 'ar_flow':                                                # CTC at the frame rate, whatever the patch
            shape['ctc_upsample'] = overrides.get('patch', shape['patch'])
        overrides = {**shape, **overrides}
    if preset == 'tiny':
        base = dict(text=t_tiny, dim=64, n_layers=2, n_heads=2, head_dim=64, head_layers=1, head_heads=2, max_len=1024)
    else:
        base = table[(kind, preset)]
    return replace(ModelConfig(kind=kind, **base), **overrides)


# ==================================================================== building blocks
class HiddenLinear(nn.Linear):
    """A bias-free Linear that is a hidden matrix of a transformer block: the only parameters Muon optimises."""

    def __init__(self, d_in, d_out):
        super().__init__(d_in, d_out, bias=False)


def zero_linear(d_in, d_out):
    """Zero-initialised Linear (AdaLN-Zero modulation, DiT output); init_weights leaves it at zero."""
    m = nn.Linear(d_in, d_out)
    nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
    m.zero_init = True
    return m


def swiglu_hidden(dim, ratio):
    return int(round(ratio * dim / 64)) * 64


class SwiGLU(nn.Module):
    def __init__(self, dim, ratio=8 / 3):
        super().__init__()
        h = swiglu_hidden(dim, ratio)
        self.w_gate, self.w_up, self.w_down = HiddenLinear(dim, h), HiddenLinear(dim, h), HiddenLinear(h, dim)
        self.w_down.is_residual_out = True

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Rotary(nn.Module):
    """RoPE tables; `forward(x, pos)` rotates (B, H, T, hd) by positions pos..pos+T (int) or a (B, T) position tensor."""

    def __init__(self, head_dim, max_len, base=10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        f = torch.outer(torch.arange(max_len).float(), inv)
        self.register_buffer('cos', f.cos(), persistent=False)
        self.register_buffer('sin', f.sin(), persistent=False)

    def forward(self, x, pos=0):
        T = x.shape[2]
        if torch.is_tensor(pos):
            cos, sin = self.cos[pos].unsqueeze(1), self.sin[pos].unsqueeze(1)     # (B, 1, T, hd/2)
        else:
            cos, sin = self.cos[pos:pos + T], self.sin[pos:pos + T]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class SelfAttention(nn.Module):
    """Multi-head self-attention: QK-norm, RoPE, optional value residual (ResFormer) and a KV cache for decoding.

    Value residual: layer n mixes its values with layer 1's values of the same tokens, v_n <- a * v_n + b * v_1
    (learned a, b). The first layer returns its raw values so the caller can pass them down as `v_first`.
    """

    def __init__(self, dim, n_heads, qk_norm=True, value_residual=False):
        super().__init__()
        self.h, self.hd = n_heads, dim // n_heads
        self.wq, self.wk, self.wv, self.wo = (HiddenLinear(dim, dim) for _ in range(4))
        self.wo.is_residual_out = True
        self.q_norm = nn.RMSNorm(self.hd) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.hd) if qk_norm else nn.Identity()
        self.v_mix = nn.Parameter(torch.tensor([0.5, 0.5])) if value_residual else None

    def forward(self, x, rope=None, pos=0, causal=False, key_mask=None, cache=None, v_first=None):
        B, T, D = x.shape
        q, k, v = (w(x).view(B, T, self.h, self.hd).transpose(1, 2) for w in (self.wq, self.wk, self.wv))
        v_raw = v
        if self.v_mix is not None and v_first is not None:
            v = self.v_mix[0] * v + self.v_mix[1] * v_first
        q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = rope(q, pos), rope(k, pos)
        if cache is not None:
            if 'k' in cache:
                k, v = torch.cat([cache['k'], k], 2), torch.cat([cache['v'], v], 2)
            cache['k'], cache['v'] = k, v
        mask = None if key_mask is None else key_mask[:, None, None, :]          # (B, 1, 1, Tk) True = attend
        is_causal = causal and mask is None and T > 1 and k.shape[2] == T
        if causal and not is_causal and T > 1:                                   # causal with a cache prefix or a padding mask
            Tk = k.shape[2]
            tri = torch.ones(T, Tk, dtype=torch.bool, device=x.device).tril(Tk - T)[None, None]
            mask = tri if mask is None else (mask & tri)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal)
        return self.wo(y.transpose(1, 2).reshape(B, T, D)), v_raw


class CrossAttention(nn.Module):
    """Queries from the stream, keys/values from a context (the text encoder). QK-norm; no RoPE across modalities.
    With a `cache` dict the context's keys/values are computed once and reused at every decoding step."""

    def __init__(self, dim, ctx_dim, n_heads, qk_norm=True):
        super().__init__()
        self.h, self.hd = n_heads, dim // n_heads
        self.wq, self.wo = HiddenLinear(dim, dim), HiddenLinear(dim, dim)
        self.wk, self.wv = HiddenLinear(ctx_dim, dim), HiddenLinear(ctx_dim, dim)
        self.wo.is_residual_out = True
        self.q_norm = nn.RMSNorm(self.hd) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.hd) if qk_norm else nn.Identity()

    def forward(self, x, ctx, ctx_mask, cache=None):
        B, T, D = x.shape
        q = self.q_norm(self.wq(x).view(B, T, self.h, self.hd).transpose(1, 2))
        if cache is not None and 'k' in cache:
            k, v = cache['k'], cache['v']
        else:
            S = ctx.shape[1]
            k = self.k_norm(self.wk(ctx).view(B, S, self.h, self.hd).transpose(1, 2))
            v = self.wv(ctx).view(B, S, self.h, self.hd).transpose(1, 2)
            if cache is not None:
                cache['k'], cache['v'] = k, v
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_mask[:, None, None, :])
        return self.wo(y.transpose(1, 2).reshape(B, T, D))


class ConvModule(nn.Module):
    """Conformer convolution module: pointwise GLU -> depthwise conv -> SiLU -> pointwise. Padding is zeroed first."""

    def __init__(self, dim, kernel):
        super().__init__()
        self.pw_in, self.pw_out = HiddenLinear(dim, 2 * dim), HiddenLinear(dim, dim)
        self.pw_out.is_residual_out = True
        self.dw = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)

    def forward(self, x, mask=None):
        x = F.glu(self.pw_in(x), dim=-1)
        if mask is not None:
            x = x * mask[..., None].to(x.dtype)
        x = self.dw(x.transpose(1, 2)).transpose(1, 2)
        return self.pw_out(F.silu(x))


class Canon1d(nn.Module):
    """Canon layer (Allen-Zhu): x + depthwise conv(x), so neighbouring tokens mix before a sublayer sees them.

    Weights and bias start at zero, so adding it changes nothing until it is trained. Causal: a token sees itself and
    the kernel - 1 tokens before it; for step-by-step decoding, cache[key] holds those last kernel - 1 inputs. Otherwise
    the window is centred, with an even kernel rounded up to the next odd one, and padding is zeroed first.
    """

    def __init__(self, dim, kernel=4, causal=True):
        super().__init__()
        assert kernel >= 2, 'a Canon layer needs at least one neighbour'
        self.causal = causal
        self.kernel = kernel if causal else kernel | 1
        self.conv = nn.Conv1d(dim, dim, self.kernel, groups=dim)
        nn.init.zeros_(self.conv.weight); nn.init.zeros_(self.conv.bias)

    def forward(self, x, mask=None, cache=None, key='canon'):
        h = x if mask is None else x * mask[..., None].to(x.dtype)
        n = self.kernel - 1
        if self.causal:
            past = cache[key] if cache is not None and key in cache else h.new_zeros(h.shape[0], n, h.shape[2])
            h = torch.cat([past, h], 1)
            if cache is not None:
                cache[key] = h[:, -n:]
        else:
            assert cache is None, 'only a causal Canon layer can decode step by step'
            h = F.pad(h, (0, 0, n // 2, n // 2))
        return x + self.conv(h.transpose(1, 2)).transpose(1, 2)


class Block(nn.Module):
    """Pre-norm transformer block: self-attention [+ conv] [+ cross-attention] + SwiGLU.

    `canon`: None, 'causal' or 'centered' puts a Canon1d on the (normalised) input of self-attention and of the MLP.

    With `adaln_dim`, the self-attention and MLP sublayers get AdaLN-Zero modulation from a conditioning vector
    (shift, scale, gate each; zero-initialised, so the block starts as the identity). The conditioning can be
    per-sample (B, C) or per-token (B, T, C).
    """

    def __init__(self, dim, n_heads, *, ctx_dim=None, conv_kernel=0, adaln_dim=None, qk_norm=True,
                 value_residual=False, mlp_ratio=8 / 3, canon=None):
        super().__init__()
        assert canon in (None, 'causal', 'centered'), canon
        affine = adaln_dim is None
        self.norm_attn = nn.RMSNorm(dim, elementwise_affine=affine)
        self.attn = SelfAttention(dim, n_heads, qk_norm, value_residual)
        self.norm_conv = nn.RMSNorm(dim) if conv_kernel else None
        self.conv = ConvModule(dim, conv_kernel) if conv_kernel else None
        self.norm_cross = nn.RMSNorm(dim) if ctx_dim else None
        self.cross = CrossAttention(dim, ctx_dim, n_heads, qk_norm) if ctx_dim else None
        self.norm_mlp = nn.RMSNorm(dim, elementwise_affine=affine)
        self.mlp = SwiGLU(dim, mlp_ratio)
        self.canon_a = Canon1d(dim, causal=canon == 'causal') if canon else None
        self.canon_m = Canon1d(dim, causal=canon == 'causal') if canon else None
        self.adaln = None
        if adaln_dim is not None:
            self.adaln = zero_linear(adaln_dim, 6 * dim)               # conditioning projection: AdamW, not Muon

    def forward(self, x, *, rope=None, pos=0, causal=False, key_mask=None, ctx=None, ctx_mask=None, cond=None,
                cache=None, v_first=None):
        if self.adaln is not None:
            mod = self.adaln(F.silu(cond))
            if mod.dim() == 2:
                mod = mod[:, None]
            sh1, sc1, g1, sh2, sc2, g2 = mod.chunk(6, dim=-1)
        else:
            sh1 = sc1 = sh2 = sc2 = 0.0
            g1 = g2 = 1.0
        h = self.norm_attn(x) * (1 + sc1) + sh1
        if self.canon_a is not None:
            assert self.canon_a.causal == causal, 'Canon layers and self-attention must agree on causality'
            h = self.canon_a(h, key_mask, cache, 'canon_a')
        h, v_raw = self.attn(h, rope, pos, causal, key_mask,
                             None if cache is None else cache.setdefault('self', {}), v_first)
        x = x + g1 * h
        if self.conv is not None:
            x = x + self.conv(self.norm_conv(x), key_mask)
        if self.cross is not None:
            x = x + self.cross(self.norm_cross(x), ctx, ctx_mask, None if cache is None else cache.setdefault('cross', {}))
        h = self.norm_mlp(x) * (1 + sc2) + sh2
        if self.canon_m is not None:
            h = self.canon_m(h, key_mask, cache, 'canon_m')
        x = x + g2 * self.mlp(h)
        return x, v_raw


def sinkhorn_knopp(M, iters=10):
    """exp(M) scaled to a doubly stochastic matrix (non-negative, rows and columns sum to 1), in log space.

    Close to the identity the iteration converges slowly: after 10 rounds the rows of a trained M can still be a few
    percent off. The closed-form rounding of Altschuler et al. 2017 removes that rest: shrink the rows above 1, then give
    the missing mass back as a rank-one term. It is a constant for the backward pass.
    """
    for _ in range(iters):
        M = M - M.logsumexp(-1, keepdim=True)
        M = M - M.logsumexp(-2, keepdim=True)
    P = M.exp()
    with torch.no_grad():
        shrink = (1 / P.sum(-1, keepdim=True)).clamp(max=1)
        Q = P * shrink
        rows, cols = (1 - Q.sum(-1)).clamp(min=0), (1 - Q.sum(-2)).clamp(min=0)
        rest = torch.outer(rows, cols) / rows.sum().clamp(min=1e-12)
    return P * shrink + rest


class LaneMix(nn.Module):
    """Manifold-constrained hyper-connection around one block: N residual lanes (B, T, N, D) instead of one stream.

      read    x_in  = sum_i softmax(h_pre)_i lane_i
      write   lanes = H lanes + h_post * delta,   H = sinkhorn_knopp(M_res), so mixing never grows the signal

    All lanes are copies at the start, so at initialisation (rows of H sum to 1, h_post = 1) this is exactly the plain
    residual stream. h_pre must then not be uniform: every lane would get the same gradient and stay a copy for good.
    It starts favouring lane layer % N instead.
    Two corners never get a real gradient, by construction: M_res and h_pre of the first block (its lanes are still
    copies) and M_res of the last (the exit averages the lanes, and a doubly stochastic H keeps the average).
    """

    def __init__(self, n, layer):
        super().__init__()
        self.M_res = nn.Parameter(4.0 * torch.eye(n))
        self.h_pre = nn.Parameter(2.0 * torch.eye(n)[layer % n])
        self.h_post = nn.Parameter(torch.ones(n))

    def read(self, lanes):
        return (lanes * self.h_pre.softmax(0)[:, None]).sum(2)

    def write(self, lanes, delta):
        with torch.autocast(lanes.device.type, enabled=False):       # bf16 would round the whole residual state every block
            mixed = torch.einsum('ij,btjd->btid', sinkhorn_knopp(self.M_res).to(lanes.dtype), lanes)
        return mixed + self.h_post[None, None, :, None] * delta[:, :, None, :]


class Stack(nn.Module):
    """A list of Blocks threading the value-residual source (layer 1's values) and per-layer caches.

    With mhc_lanes = N > 1 the input is copied to N residual lanes, each block reads a mix of them and writes its update
    to all of them (LaneMix), and the output is their average.
    """

    def __init__(self, n_layers, dim, n_heads, mhc_lanes=1, **block_kw):
        super().__init__()
        assert mhc_lanes >= 1, mhc_lanes
        vr = block_kw.pop('value_residual', False)
        self.blocks = nn.ModuleList([Block(dim, n_heads, value_residual=vr and i > 0, **block_kw) for i in range(n_layers)])
        self.n_lanes = mhc_lanes
        self.lanes = nn.ModuleList([LaneMix(mhc_lanes, i) for i in range(n_layers)]) if mhc_lanes > 1 else None

    def forward(self, x, caches=None, **kw):
        v_first = None
        if self.lanes is not None:                                     # (B, T, D) -> (B, T, N, D), at least fp32
            x = x.to(torch.promote_types(x.dtype, torch.float32))[:, :, None].expand(-1, -1, self.n_lanes, -1)
        for i, blk in enumerate(self.blocks):
            x_in = x if self.lanes is None else self.lanes[i].read(x)
            y, v = blk(x_in, cache=None if caches is None else caches[i], v_first=v_first, **kw)
            x = y if self.lanes is None else self.lanes[i].write(x, y - x_in)
            if i == 0:
                v_first = v
        return x if self.lanes is None else x.mean(2)

    def new_caches(self):
        return [dict() for _ in self.blocks]


def timestep_embedding(t, dim, max_period=10000.0):
    """Sinusoidal embedding of flow time t in [0, 1] (scaled by 1000 as in DiT)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = 1000.0 * t.float()[:, None] * freqs[None]
    return torch.cat([a.cos(), a.sin()], -1)


class TimestepMLP(nn.Module):
    def __init__(self, dim, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.fc1, self.fc2 = nn.Linear(freq_dim, dim), nn.Linear(dim, dim)

    def forward(self, t):
        return self.fc2(F.silu(self.fc1(timestep_embedding(t, self.freq_dim))))


class FinalLayer(nn.Module):
    """AdaLN (shift, scale) + zero-initialised output projection: the DiT's velocity starts at exactly zero."""

    def __init__(self, dim, cond_dim, out_dim):
        super().__init__()
        self.norm = nn.RMSNorm(dim, elementwise_affine=False)
        self.adaln = zero_linear(cond_dim, 2 * dim)
        self.out = zero_linear(dim, out_dim)

    def forward(self, x, cond):
        mod = self.adaln(F.silu(cond))
        if mod.dim() == 2:
            mod = mod[:, None]
        shift, scale = mod.chunk(2, -1)
        return self.out(self.norm(x) * (1 + scale) + shift)


class TextEncoder(nn.Module):
    """Bidirectional Conformer-style encoder over Turkish characters: self-attention (RoPE) + depthwise conv + SwiGLU.

    Position 0 of the output is a learned "null" token that is always attendable: with the text dropped (CFG) the
    decoder's cross-attention sees only that token, so no attention row is ever fully masked.
    """

    def __init__(self, c: TextEncoderConfig, max_len, qk_norm=True, value_residual=True, canon=False):
        super().__init__()
        self.emb = nn.Embedding(c.vocab, c.dim, padding_idx=0)
        self.null = nn.Parameter(torch.zeros(1, 1, c.dim))
        self.rope = Rotary(c.dim // c.n_heads, max_len)
        self.stack = Stack(c.n_layers, c.dim, c.n_heads, conv_kernel=c.conv_kernel, qk_norm=qk_norm,
                           value_residual=value_residual, canon='centered' if canon else None)
        self.norm = nn.RMSNorm(c.dim)

    def forward(self, text, text_mask, drop=None):
        """text (B, L) ids, text_mask (B, L) bool, drop (B,) bool -> (H (B, L+1, D), mask (B, L+1))."""
        h = self.stack(self.emb(text), rope=self.rope, key_mask=text_mask)
        if drop is not None:                                 # CFG: the decoder will see only the null token
            text_mask = text_mask & ~drop[:, None]
        h = self.norm(h) * text_mask[..., None].to(h.dtype)
        null = self.null.expand(h.shape[0], 1, -1).to(h.dtype)
        ones = torch.ones_like(text_mask[:, :1])
        return torch.cat([null, h], 1), torch.cat([ones, text_mask], 1)


def init_weights(model, n_layers):
    """GPT-2 style init: N(0, 0.02), residual-output projections scaled by 1/sqrt(2 * depth); learned position
    tables N(0, 0.02); zero-initialised layers (AdaLN-Zero) stay zero."""
    for m in model.modules():
        if isinstance(m, nn.Linear) and not getattr(m, 'zero_init', False):
            std = 0.02 * (2 * n_layers) ** -0.5 if getattr(m, 'is_residual_out', False) else 0.02
            nn.init.normal_(m.weight, 0.0, std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()
    for name, p in model.named_parameters():
        if name.endswith(('.pos', 'depth_pos')):
            nn.init.normal_(p, 0.0, 0.02)


def lengths_to_mask(lengths, T):
    return torch.arange(T, device=lengths.device)[None] < lengths[:, None]


def char_ctc_loss(logits, in_len, text, text_len):
    """CTC between per-frame character logits (B, T, V) and the text ids (B, L); id 0 (padding) is the blank.
    Clips that CTC cannot align are left out: empty text, or fewer frames than characters plus the blanks that repeated
    letters need. With none left the loss is a zero that still backpropagates."""
    repeats = ((text[:, 1:] == text[:, :-1]) & lengths_to_mask(text_len - 1, text.shape[1] - 1)).sum(1)
    ok = (text_len > 0) & (in_len >= text_len + repeats)
    logits = logits[ok].float()
    if not bool(ok.any()):
        return logits.sum()
    return F.ctc_loss(logits.log_softmax(-1).transpose(0, 1), text[ok], in_len[ok], text_len[ok], blank=0, zero_infinity=True)


# ==================================================================== flow matching (OT-CFM)
class FlowMatching:
    """Optimal-transport conditional flow matching (Lipman et al. 2023, minibatch-free OT path).

    x_t = (1 - (1 - s) t) x0 + t x1, target velocity u = x1 - (1 - s) x0, with x0 ~ N(0, I), x1 = data, s = sigma_min.
    Training times are logit-normal (SD3): t = sigmoid(N(0, 1)), which spends the steps where the task is hardest.
    Sampling: Euler or midpoint over a sway-warped grid (F5-TTS: t' = t + s (cos(pi t / 2) - 1 + t), s < 0 puts more
    steps near t = 0) with classifier-free guidance v = v_u + w (v_c - v_u).
    Prompt-consistency inference: the first Tp frames are known (the prompt), so their path is known too. `solve` puts
    them back on it before every velocity call; integrated freely they drift, since training has no loss on them.

    Shortcut models (Frans et al. 2024, "One Step Diffusion via Shortcut Models") also get the step size d. d = 0 asks for the
    velocity at time t; d > 0 for the average velocity over [t, t + d], so one Euler step of that size lands where many small
    ones would. SC_SHARE of the training items learn it from the model itself: the target of a step d is the mean velocity of
    two steps d / 2. The half steps of the smallest d are asked with d = 0, as in the paper: that is the velocity the data
    teaches. No item is ever trained at d = 1/32, so a target taken there would rest on nothing.
    """
    SC_SHARE, SC_SECTIONS, SC_CLIP = 0.25, (2, 4, 8, 16), 20.0       # d = 1 / sections; |velocity| limit, in stds of the data

    def __init__(self, sigma_min=1e-5):
        self.sigma_min = sigma_min

    @staticmethod
    def sample_t(n, device, generator=None):
        return torch.sigmoid(torch.randn(n, device=device, generator=generator))

    def path(self, x1, t, x0=None, generator=None):
        if x0 is None:
            x0 = torch.randn(x1.shape, device=x1.device, dtype=x1.dtype, generator=generator)
        tt = t.view(-1, *[1] * (x1.dim() - 1))
        xt = (1 - (1 - self.sigma_min) * tt) * x0 + tt * x1
        return xt, x1 - (1 - self.sigma_min) * x0

    def training_batch(self, x1, velocity=None, free=None, generator=None):
        """-> (x_t, t, d, target velocity, rows with a self-consistency target). d and rows are None without `velocity`, which
        makes it plain flow matching. velocity(x, t, d, rows) -> the model's velocity for the rows (bool mask) of the batch.
        free: broadcastable to x1, True where the model has to generate; elsewhere the path is known and followed exactly."""
        N, dev = x1.shape[0], x1.device
        t = self.sample_t(N, dev, generator)
        if velocity is None:
            xt, u = self.path(x1, t, generator=generator)
            return xt, t, None, u, None
        rows = torch.rand(N, device=dev, generator=generator) < self.SC_SHARE
        level = torch.randint(len(self.SC_SECTIONS), (N,), device=dev, generator=generator)
        sections = torch.tensor(self.SC_SECTIONS, device=dev)[level]
        k = (torch.rand(N, device=dev, generator=generator) * sections).floor()        # t = k d, from 0 to 1 - d
        d = torch.where(rows, 1.0 / sections, torch.zeros_like(t))
        t = torch.where(rows, k / sections, t)
        xt, u = self.path(x1, t, generator=generator)
        if bool(rows.any()):
            u = u.float().clone()
            u[rows] = self.consistency_target(velocity, xt[rows].float(), t[rows], d[rows], rows, u[rows],
                                              None if free is None else free[rows])
        return xt, t, d, u, rows

    @torch.no_grad()
    def consistency_target(self, velocity, x, t, d, rows, known, free):
        h = d / 2
        ask = torch.where(d <= 1 / max(self.SC_SECTIONS), torch.zeros_like(h), h)

        def v(x, t):
            y = torch.nan_to_num(velocity(x, t, ask, rows).float(), nan=0.0).clamp(-self.SC_CLIP, self.SC_CLIP)
            return y if free is None else torch.where(free, y, known)

        v1 = v(x, t)
        v2 = v(x + h.view(-1, *[1] * (x.dim() - 1)) * v1, t + h)
        torch.clear_autocast_cache()       # autocast keeps the weights it cast here, without a graph: the training pass must not get those
        return 0.5 * (v1 + v2)

    @staticmethod
    def loss(v, u, w, rows=None):
        """Mean squared error over the frames of weight w (v's shape with a last dim of 1) -> (loss, dict to log).
        `flow` is the plain flow-matching error alone, so runs with and without shortcut stay comparable; `sc` the
        self-consistency error of `rows`."""
        e, M = ((v.float() - u.float()) ** 2) * w, v.shape[-1]
        loss = e.sum() / (w.sum() * M).clamp(min=1)
        if rows is None:
            return loss, dict(flow=loss.detach())
        per, n = e.detach().flatten(1).sum(1), w.float().flatten(1).sum(1) * M
        share = lambda r: per[r].sum() / n[r].sum().clamp(min=1)
        return loss, dict(flow=share(~rows), sc=share(rows))

    @staticmethod
    def time_grid(n_steps, sway=-1.0, device='cpu'):
        t = torch.linspace(0, 1, n_steps + 1, device=device)
        if sway:
            t = t + sway * (torch.cos(math.pi / 2 * t) - 1 + t)
        return t

    def solve(self, velocity, x0, n_steps=10, solver='midpoint', sway=-1.0, cfg_scale=1.0, prompt=None, shortcut=False):
        """velocity(x, t (B,), guided: bool) -> (v_cond, v_uncond or None). Integrates t: 0 -> 1.
        prompt (B, Tp, D): data that x[:, :Tp] must reach; it is pinned to its exact path and returned unchanged.
        shortcut: velocity gets the step size (B,) as a fourth argument: that of the Euler step, or 0 with midpoint, which
        needs the velocity at one moment."""
        grid = self.time_grid(n_steps, sway, x0.device)
        Tp = 0 if prompt is None else prompt.shape[1]

        def v(x, t, d=0.0):
            if Tp:
                x = torch.cat([(1 - (1 - self.sigma_min) * t) * x0[:, :Tp] + t * prompt, x[:, Tp:]], 1)
            tb = torch.full((x.shape[0],), float(t), device=x.device)
            vc, vu = velocity(x, tb, cfg_scale != 1.0, *([torch.full_like(tb, float(d))] if shortcut else []))
            return vc if vu is None else vu + cfg_scale * (vc - vu)

        x = x0
        for i in range(n_steps):
            t0, t1 = grid[i], grid[i + 1]
            dt = t1 - t0
            if solver == 'euler':
                x = x + dt * v(x, t0, dt)
            elif solver == 'midpoint':
                x = x + dt * v(x + 0.5 * dt * v(x, t0), t0 + 0.5 * dt)
            else:
                raise ValueError(solver)
        return torch.cat([prompt, x[:, Tp:]], 1) if Tp else x


class StepSize(nn.Module):
    """Conditioning on the shortcut step size d, added to the time embedding. Its output layer starts at zero: no effect at first."""

    def __init__(self, dim):
        super().__init__()
        self.d_emb, self.d_proj = TimestepMLP(dim), zero_linear(dim, dim)

    def forward(self, d):
        return self.d_proj(self.d_emb(d))


def sampler_settings(c, n_steps, solver, sway, default):
    """Fill in what the caller left open. A shortcut model is trained on equal Euler steps of 1/2 to 1/16, so that is its default."""
    d = (8, 'euler', 0.0) if c.shortcut else default
    return tuple(b if a is None else a for a, b in zip((n_steps, solver, sway), d))


# ==================================================================== model 1: AR backbone + local flow-matching head
class LocalFlowHead(nn.Module):
    """Small AdaLN-Zero DiT that maps one backbone state c_t to one Mel patch.

    Tokens: the previous patch's P frames (clean, so patch borders join up) followed by the P noisy frames being
    generated; bidirectional attention over the 2P tokens, learned positions. Conditioning = time embedding + c_t,
    where c_t is swapped for a learned null vector (CFG) with probability cond_drop during training.
    """

    def __init__(self, c: ModelConfig):
        super().__init__()
        d, P = c.head_dim, c.patch
        self.P, self.n_mels = P, c.n_mels
        self.inp = nn.Linear(c.n_mels, d)
        self.pos = nn.Parameter(torch.zeros(1, 2 * P, d))
        self.t_emb = TimestepMLP(d)
        self.c_proj = nn.Linear(c.dim, d)
        self.null_c = nn.Parameter(torch.zeros(1, c.dim))
        self.stack = Stack(c.head_layers, d, c.head_heads, adaln_dim=d, qk_norm=c.qk_norm,
                           value_residual=c.value_residual, mlp_ratio=c.mlp_ratio, canon='centered' if c.canon else None)
        self.final = FinalLayer(d, d, c.n_mels)
        self.step = StepSize(d) if c.shortcut else None

    def forward(self, x_t, t, c, prev, d=None):
        """x_t, prev: (N, P, n_mels); t: (N,); c: (N, dim); d: (N,) step sizes for a shortcut model, None = 0
        -> velocity (N, P, n_mels)."""
        h = self.inp(torch.cat([prev, x_t], 1)) + self.pos
        cond = self.t_emb(t).to(h.dtype) + self.c_proj(c)
        if self.step is not None:
            cond = cond + self.step(torch.zeros_like(t) if d is None else d).to(h.dtype)
        h = self.stack(h, cond=cond)
        return self.final(h[:, self.P:], cond)


class ARFlowTTS(nn.Module):
    """Text encoder -> causal patch backbone (self-attn + cross-attn to text) -> local flow head + stop head
    [+ character CTC head on the backbone states, training only].

    Mel inputs are normalised log-Mel (B, T, n_mels) at 93.75 Hz; T is padded up to a multiple of `patch`.

    Two kinds of guidance. cond_drop trains the flow head without its condition c_t: that unconditional velocity knows
    only the previous patch. backbone_text_drop trains the whole backbone without the text: the unconditional state still
    knows the speaker and all the audio so far, so what guidance amplifies is the text alone.
    """

    def __init__(self, c: ModelConfig):
        super().__init__()
        if c.use_mas:
            raise ValueError('use_mas is for f5_flow')
        self.c, P, d = c, c.patch, c.dim
        self.text_enc = TextEncoder(c.text, c.max_len, c.qk_norm, c.value_residual, c.canon)
        self.spk = nn.Embedding(c.n_speakers, d)
        self.patch_in = nn.Linear(P * c.n_mels, d)
        self.bos = nn.Parameter(torch.zeros(1, 1, d))
        self.rope = Rotary(d // c.n_heads, c.max_len)
        self.backbone = Stack(c.n_layers, d, c.n_heads, ctx_dim=c.text.dim, qk_norm=c.qk_norm,
                              value_residual=c.value_residual, mlp_ratio=c.mlp_ratio, mhc_lanes=c.mhc_lanes,
                              canon='causal' if c.canon else None)
        self.norm = nn.RMSNorm(d)
        self.stop = nn.Linear(d, 1)
        self.ctc_head = nn.Linear(d, c.ctc_upsample * c.text.vocab) if c.ctc_weight > 0 else None
        self.head = LocalFlowHead(c)
        self.fm = FlowMatching(c.sigma_min)
        init_weights(self, c.n_layers)

    # ---- shapes
    def patchify(self, mel, mel_mask):
        B, T, M = mel.shape
        P = self.c.patch
        pad = (-T) % P
        if pad:
            mel = F.pad(mel, (0, 0, 0, pad)); mel_mask = F.pad(mel_mask, (0, pad))
        n = mel.shape[1] // P
        return mel.view(B, n, P * M), mel_mask.view(B, n, P)            # patches, per-frame validity

    def embed_inputs(self, patches, bos=False):
        """(B, n, P*M) patches -> (B, n [+1], d) backbone inputs, optionally led by the learned BOS vector."""
        x = self.patch_in(patches)
        return torch.cat([self.bos.expand(x.shape[0], 1, -1).to(x.dtype), x], 1) if bos else x

    def backbone_states(self, x, H, H_mask, speaker, caches=None, pos=0):
        """Embedded inputs (B, n, d) -> normalised states c_t (B, n, d). With caches: incremental decoding from `pos`."""
        x = x + self.spk(speaker)[:, None]
        return self.norm(self.backbone(x, caches, rope=self.rope, pos=pos, causal=True, ctx=H, ctx_mask=H_mask))

    # ---- training
    def forward(self, text, text_mask, mel, mel_mask, speaker, generator=None):
        """Returns dict(loss, flow, stop[, sc][, ctc]). mel (B, T, n_mels) normalised; mel_mask (B, T) bool; speaker (B,) ids."""
        c, P, M = self.c, self.c.patch, self.c.n_mels
        B = text.shape[0]
        text_drop = None
        if c.backbone_text_drop > 0:                                    # per utterance; off = no extra random draw
            text_drop = torch.rand(B, device=text.device, generator=generator) < c.backbone_text_drop
        H, H_mask = self.text_enc(text, text_mask, drop=text_drop)
        X, fmask = self.patchify(mel, mel_mask)                        # (B, n, P*M), (B, n, P)
        n = X.shape[1]
        pmask = fmask.any(-1)                                           # patches with at least one real frame
        X_in = X
        if c.input_noise and self.training:
            X_in = X + c.input_noise * torch.randn(X.shape, device=X.device, dtype=X.dtype, generator=generator)
        # teacher forcing: position t sees patches < t (the first input is a learned BOS vector)
        h = self.backbone_states(self.embed_inputs(X_in[:, :-1], bos=True), H, H_mask, speaker)   # (B, n, d)

        # stop head: 1 on each utterance's last real patch
        last = pmask.sum(1) - 1
        stop_tgt = F.one_hot(last, n).to(h.dtype)
        stop_logit = self.stop(h).squeeze(-1)
        stop_loss = F.binary_cross_entropy_with_logits(
            stop_logit[pmask].float(), stop_tgt[pmask].float(),
            pos_weight=torch.tensor(c.stop_pos_weight, device=h.device))

        # flow head on every real patch, r noise draws each
        r = c.flow_repeats
        prev = torch.cat([torch.zeros_like(X[:, :1]), X[:, :-1]], 1)
        cs, x1, pv, fm = h[pmask], X[pmask], prev[pmask], fmask[pmask]
        if r > 1:
            cs, x1, pv, fm = (z.repeat_interleave(r, 0) for z in (cs, x1, pv, fm))
        N = cs.shape[0]
        drop = torch.rand(N, device=h.device, generator=generator) < c.cond_drop
        cs = torch.where(drop[:, None], self.head.null_c.to(cs.dtype), cs)
        x1, pv = x1.view(N, P, M), pv.view(N, P, M)
        teacher = (lambda x, t, d, rows: self.head(x, t, cs[rows], pv[rows], d)) if c.shortcut else None
        xt, t, dt, u, rows = self.fm.training_batch(x1, teacher, fm[..., None], generator)
        v = self.head(xt, t, cs, pv, dt)
        flow_loss, parts = self.fm.loss(v, u, fm[..., None].to(v.dtype), rows)      # padded frames of the last patch don't count
        out = dict(loss=flow_loss + stop_loss, stop=stop_loss.detach(), **parts)
        if self.ctc_head is not None:                                   # not on text-dropped rows: they must stay text-free
            tlen = text_mask.sum(1) if text_drop is None else text_mask.sum(1) * ~text_drop
            up = c.ctc_upsample                                         # (B, n, up * V) -> (B, n * up, V)
            ctc = char_ctc_loss(self.ctc_head(h).reshape(B, n * up, -1), pmask.sum(1) * up, text, tlen)
            out.update(loss=out['loss'] + c.ctc_weight * ctc, ctc=ctc.detach())
        return out

    # ---- sampling
    @torch.no_grad()
    def generate(self, text, text_mask, speaker, prompt_mel=None, max_patches=400, n_steps=None, cfg_scale=2.0,
                 solver=None, sway=None, stop_threshold=0.5, temperature=1.0, min_patches=2, generator=None,
                 text_cfg=None):
        """text: prompt text + target text when cloning. prompt_mel: (B or 1, Tp, n_mels) normalised Mel prefix,
        Tp a multiple of `patch`. Returns a list of (T_i, n_mels) normalised Mel tensors (generated part only).

        text_cfg: where the unconditional velocity comes from when cfg_scale != 1. True: a second backbone stream that
        gets the same audio but no text, as rows B..2B of one batch with their own KV caches. False: the head's null
        vector. None: True for a model trained with backbone_text_drop. The stop head only reads the stream with text.
        n_steps, solver, sway: default 10 midpoint steps with sway -1; 8 equal Euler steps for a shortcut model."""
        c, P, M = self.c, self.c.patch, self.c.n_mels
        n_steps, solver, sway = sampler_settings(c, n_steps, solver, sway, (10, 'midpoint', -1.0))
        B, dev = text.shape[0], text.device
        two = cfg_scale != 1.0 and (c.backbone_text_drop > 0 if text_cfg is None else text_cfg)
        H, H_mask = self.text_enc(text, text_mask)
        if two:
            Hu, Hu_mask = self.text_enc(text, text_mask, drop=torch.ones(B, dtype=torch.bool, device=dev))
            H, H_mask, speaker = torch.cat([H, Hu]), torch.cat([H_mask, Hu_mask]), torch.cat([speaker, speaker])
        both = lambda x: torch.cat([x, x]) if two else x                # the audio is the same in both streams
        caches = self.backbone.new_caches()
        pm = torch.zeros(B, 0, P * M, device=dev)
        if prompt_mel is not None:
            Pp = prompt_mel.shape[1] // P
            pm = prompt_mel[:, :Pp * P].reshape(prompt_mel.shape[0], Pp, P * M).expand(B, -1, -1)
        prev = pm[:, -1] if pm.shape[1] else torch.zeros(B, P * M, device=dev)
        x = self.embed_inputs(both(pm), bos=True)                     # BOS + prompt patches, one cached pass
        h = self.backbone_states(x, H, H_mask, speaker, caches, 0)[:, -1]
        pos = x.shape[1]
        out, done = [], torch.zeros(B, dtype=torch.bool, device=dev)
        n_out = torch.full((B,), max_patches, device=dev)
        null = self.head.null_c.expand(B, -1)
        for i in range(max_patches):
            def velocity(xt, t, guided, d=None, h=h, prev=prev):
                pv = prev.view(B, P, M)
                if not guided:
                    return self.head(xt, t, h, pv, d), None
                v = self.head(torch.cat([xt, xt]), torch.cat([t, t]), h if two else torch.cat([h, null]), torch.cat([pv, pv]),
                              None if d is None else torch.cat([d, d]))
                return v[:B], v[B:]
            x0 = temperature * torch.randn(B, P, M, device=dev, generator=generator)
            patch = self.fm.solve(velocity, x0, n_steps, solver, sway, cfg_scale, shortcut=c.shortcut).reshape(B, P * M)
            out.append(patch)
            stop = torch.sigmoid(self.stop(h[:B]).squeeze(-1)) > stop_threshold
            newly = stop & ~done & (i + 1 >= min_patches)
            n_out = torch.where(newly, torch.full_like(n_out, i + 1), n_out)
            done = done | newly
            if bool(done.all()):
                break
            h = self.backbone_states(self.embed_inputs(both(patch)[:, None]), H, H_mask, speaker, caches, pos)[:, -1]
            pos += 1
            prev = patch
        mel = torch.stack(out, 1).view(B, -1, M)
        return [mel[b, :int(n_out[b]) * P] for b in range(B)]


# ==================================================================== model 2: non-autoregressive flow-matching DiT
class DurationPredictor(nn.Module):
    """Per-character durations (in Mel frames) from the text encoder. Positive by softplus.

    Trained with MSE on log of the utterance total (no aligner needed), or on per-character log durations when an
    aligner (e.g. MAS) supplies them. Punctuation and spaces can carry pauses because each character has its own value.
    """

    def __init__(self, dim, hidden=256, kernel=3):
        super().__init__()
        self.conv1 = nn.Conv1d(dim, hidden, kernel, padding=kernel // 2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2)
        self.norm1, self.norm2 = nn.RMSNorm(hidden), nn.RMSNorm(hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, h, mask):
        x = h.detach() * mask[..., None]                     # the duration loss doesn't pull on the text encoder
        x = self.norm1(F.silu(self.conv1(x.transpose(1, 2)).transpose(1, 2))) * mask[..., None]
        x = self.norm2(F.silu(self.conv2(x.transpose(1, 2)).transpose(1, 2))) * mask[..., None]
        return F.softplus(self.out(x).squeeze(-1)) * mask    # (B, L) frames per character


class MMDiTFlowTTS(nn.Module):
    """Text encoder + duration predictor + cross-attention AdaLN-Zero DiT over the full Mel sequence.

    Each Mel frame token is [noisy frame x_t ; masked condition frame ; keep bit] projected to `dim`. The condition holds
    the real Mel outside a random span (70-100% of the clip) and zeros inside it; loss only on the span. The keep bit is
    1 where the condition is real: normalised Mel has mean zero, so a hidden frame would otherwise look like an average
    one. At inference the condition is the prompt Mel followed by zeros, so the prompt carries the voice (in-context
    cloning). CFG: with probability cond_drop both text and prompt are hidden; with prompt_drop the prompt alone.
    """
    frame_text_input = False                                 # F5AlignedFlowTTS: frame tokens also carry aligned text

    def __init__(self, c: ModelConfig):
        super().__init__()
        if c.use_mas and not self.frame_text_input:
            raise ValueError('use_mas is for f5_flow')
        self.c, d = c, c.dim
        self.text_enc = TextEncoder(c.text, c.max_len, c.qk_norm, c.value_residual, c.canon)
        self.dur = DurationPredictor(c.text.dim)
        self.inp = nn.Linear(2 * c.n_mels + 1 + (c.text.dim if self.frame_text_input else 0), d)
        self.spk = nn.Embedding(c.n_speakers, d)
        self.t_emb = TimestepMLP(d)
        self.rope = Rotary(d // c.n_heads, c.max_len)
        self.dit = Stack(c.n_layers, d, c.n_heads, ctx_dim=c.text.dim, adaln_dim=d, qk_norm=c.qk_norm,
                         value_residual=c.value_residual, mlp_ratio=c.mlp_ratio, mhc_lanes=c.mhc_lanes,
                         canon='centered' if c.canon else None)
        self.final = FinalLayer(d, d, c.n_mels)
        self.step = StepSize(d) if c.shortcut else None
        self.ctc_head = nn.Linear(d, c.text.vocab) if c.ctc_weight > 0 else None
        self.fm = FlowMatching(c.sigma_min)
        init_weights(self, c.n_layers)

    def frame_text(self, H, dur, text_mask, mel_mask, drop=None):
        """Text on the Mel timeline (B, T, text dim) for the frame tokens. None: this model has only cross-attention."""
        return None

    def align(self, H, text_mask, mel, mel_mask, drop):
        """(durations (B, L) from an aligner, alignment loss), or None: this model has no aligner."""
        return None

    def dit_states(self, x_t, cond_mel, keep_mask, t, H, H_mask, mel_mask, speaker, txt=None, d=None):
        """keep_mask (B, T) bool: frames where cond_mel is real. txt: the output of frame_text. d (B,): step sizes for a
        shortcut model, None = 0. Returns DiT hidden states and the conditioning vector."""
        parts = [x_t, cond_mel, keep_mask[..., None].to(x_t.dtype)]
        h = self.inp(torch.cat(parts if txt is None else parts + [txt.to(x_t.dtype)], -1))
        cond = self.t_emb(t).to(h.dtype) + self.spk(speaker)
        if self.step is not None:
            cond = cond + self.step(torch.zeros_like(t) if d is None else d).to(h.dtype)
        return self.dit(h, rope=self.rope, key_mask=mel_mask, ctx=H, ctx_mask=H_mask, cond=cond), cond

    def velocity(self, x_t, cond_mel, keep_mask, t, H, H_mask, mel_mask, speaker, *txt_d):
        return self.final(*self.dit_states(x_t, cond_mel, keep_mask, t, H, H_mask, mel_mask, speaker, *txt_d))

    @staticmethod
    def span_mask(mel_mask, generator=None, lo=0.7, hi=1.0):
        """True inside one random contiguous span covering lo..hi of each clip's real frames."""
        B, T = mel_mask.shape
        L = mel_mask.sum(1).float()
        frac = lo + (hi - lo) * torch.rand(B, device=L.device, generator=generator)
        n = (frac * L).long().clamp(min=1)
        start = (torch.rand(B, device=L.device, generator=generator) * (L - n + 1).clamp(min=1)).long()
        ar = torch.arange(T, device=L.device)[None]
        return (ar >= start[:, None]) & (ar < (start + n)[:, None]) & mel_mask

    def forward(self, text, text_mask, mel, mel_mask, speaker, durations=None, generator=None):
        """mel (B, T, n_mels) normalised. durations: optional (B, L) per-character frame counts from an aligner."""
        c = self.c
        B = text.shape[0]
        drop_all = torch.rand(B, device=mel.device, generator=generator) < c.cond_drop
        drop_prompt = drop_all | (torch.rand(B, device=mel.device, generator=generator) < c.prompt_drop)
        H, H_full_mask = self.text_enc(text, text_mask)
        H_mask = H_full_mask.clone()
        H_mask[:, 1:] &= ~drop_all[:, None]                  # CFG: dropped rows cross-attend to the null token only
        span = self.span_mask(mel_mask, generator)
        keep = mel_mask & ~span & ~drop_prompt[:, None]
        cond_mel = mel * keep[..., None].to(mel.dtype)
        d = self.dur(H[:, 1:], text_mask.to(H.dtype))        # from the full text: text dropout only hides it from the DiT
        aligned = self.align(H, text_mask, mel, mel_mask, drop_all) if durations is None else None
        if aligned is not None:
            durations = aligned[0]
        txt = self.frame_text(H, d if durations is None else durations, text_mask, mel_mask, drop_all)

        def teacher(x, t, dt, r):                            # the model on rows r of this batch, for self-consistency targets
            return self.velocity(x, cond_mel[r], keep[r], t, H[r], H_mask[r], mel_mask[r], speaker[r],
                                 None if txt is None else txt[r], dt)

        xt, t, dt, u, rows = self.fm.training_batch(mel, teacher if c.shortcut else None, span[..., None], generator)
        h, cond = self.dit_states(xt, cond_mel, keep, t, H, H_mask, mel_mask, speaker, txt, *([dt] if c.shortcut else []))
        v = self.final(h, cond)
        flow_loss, parts = self.fm.loss(v, u, span[..., None].to(v.dtype), rows)

        if durations is not None:
            dur_loss = (((torch.log1p(d) - torch.log1p(durations.float())) ** 2) * text_mask).sum() / text_mask.sum()
        else:
            dur_loss = F.mse_loss(torch.log(d.sum(1) + 1), torch.log(mel_mask.sum(1).float() + 1))
        out = dict(loss=flow_loss + 0.1 * dur_loss, dur=dur_loss.detach(), **parts)
        if aligned is not None:
            out.update(loss=out['loss'] + c.align_weight * aligned[1], align=aligned[1].detach())
        if self.ctc_head is not None:                        # not on text-dropped rows: they must stay text-free for CFG
            ctc = char_ctc_loss(self.ctc_head(h), mel_mask.sum(1), text, text_mask.sum(1) * ~drop_all)
            out.update(loss=out['loss'] + c.ctc_weight * ctc, ctc=ctc.detach())
        return out

    @torch.no_grad()
    def predict_frames(self, text, text_mask):
        H, _ = self.text_enc(text, text_mask)
        return self.dur(H[:, 1:], text_mask.to(H.dtype)).sum(1).round().long().clamp(min=8)

    @torch.no_grad()
    def generate(self, text, text_mask, speaker, prompt_mel=None, total_frames=None, n_steps=None, cfg_scale=2.0,
                 solver=None, sway=None, temperature=1.0, generator=None, pci=True):
        """text: prompt text + target text when cloning; prompt_mel (B or 1, Tp, n_mels) normalised.
        total_frames (B,) includes the prompt; default = duration predictor. Returns list of generated (T_i, n_mels).
        pci: keep the prompt frames of x_t on their exact flow path (FlowMatching.solve); no effect without a prompt.
        n_steps, solver, sway: default 16 Euler steps with sway -1; 8 equal Euler steps for a shortcut model."""
        n_steps, solver, sway = sampler_settings(self.c, n_steps, solver, sway, (16, 'euler', -1.0))
        B, dev, M = text.shape[0], text.device, self.c.n_mels
        Tp = 0 if prompt_mel is None else prompt_mel.shape[1]
        if total_frames is None:
            total_frames = self.predict_frames(text, text_mask)
        total_frames = torch.as_tensor(total_frames, device=dev).clamp(min=Tp + 8)
        T = int(total_frames.max())
        mel_mask = lengths_to_mask(total_frames, T)
        cond_mel, keep = torch.zeros(B, T, M, device=dev), torch.zeros(B, T, dtype=torch.bool, device=dev)
        if Tp:
            cond_mel[:, :Tp], keep[:, :Tp] = prompt_mel.expand(B, -1, -1), True
        H, H_mask = self.text_enc(text, text_mask)
        hide = torch.ones(B, dtype=torch.bool, device=dev)
        Hu, Hu_mask = self.text_enc(text, text_mask, drop=hide)
        d = self.dur(H[:, 1:], text_mask.to(H.dtype))
        txt, txt_u = (self.frame_text(H, d, text_mask, mel_mask, drop) for drop in (None, hide))

        def velocity(xt, t, guided, *d):                     # d: the step size, only for a shortcut model
            if not guided:
                return self.velocity(xt, cond_mel, keep, t, H, H_mask, mel_mask, speaker, txt, *d), None
            v = self.velocity(torch.cat([xt, xt]), torch.cat([cond_mel, torch.zeros_like(cond_mel)]),
                              torch.cat([keep, torch.zeros_like(keep)]), torch.cat([t, t]), torch.cat([H, Hu]),
                              torch.cat([H_mask, Hu_mask]), torch.cat([mel_mask, mel_mask]), torch.cat([speaker, speaker]),
                              None if txt is None else torch.cat([txt, txt_u]), *(torch.cat([x, x]) for x in d))
            return v[:B], v[B:]

        x0 = temperature * torch.randn(B, T, M, device=dev, generator=generator)
        mel = self.fm.solve(velocity, x0, n_steps, solver, sway, cfg_scale, prompt=cond_mel[:, :Tp] if pci and Tp else None,
                            shortcut=self.c.shortcut)
        return [mel[b, Tp:int(total_frames[b])] for b in range(B)]


# ==================================================================== model 3: the same DiT with text aligned to the frames
def align_text(h, dur, text_mask, mel_mask, width=0.5):
    """Spread character states h (B, L, D) over the Mel frames by their relative durations dur (B, L) -> (B, T, D).

    The durations are scaled to add up to the clip's length, which puts the centre of every character on the timeline; a
    frame gets a softmax over the squared distances to the centres (Gaussian upsampling). All characters of a clip share
    one Gaussian width, `width` x the mean duration: with that the expected character index can only grow from frame to
    frame, whatever the durations are. Differentiable, so the flow loss can move the borders between characters.
    Positions are computed in fp32 (bf16 cannot tell frame 1001 from 1002). Frames after the clip's end are zero.
    """
    dur = dur.float() * text_mask
    T = mel_mask.sum(1, keepdim=True).float()
    w = dur * T / dur.sum(1, keepdim=True).clamp(min=1e-6)
    centre = w.cumsum(1) - 0.5 * w                                                   # (B, L), in frames
    sigma = (width * T / text_mask.sum(1, keepdim=True).clamp(min=1)).clamp(min=1e-6)
    t = torch.arange(mel_mask.shape[1], device=h.device, dtype=torch.float32) + 0.5
    logits = -0.5 * ((t[None, :, None] - centre[:, None]) / sigma[..., None]) ** 2   # (B, T, L)
    a = logits.masked_fill(~text_mask[:, None], -1e9).softmax(-1)                    # finite: a clip without text gives 0, not NaN
    return (a.to(h.dtype) @ h) * mel_mask[..., None].to(h.dtype)


def monotonic_alignment_search(log_prob, frames=None, chars=None):
    """The best monotonic alignment of T frames to L characters (Glow-TTS): Viterbi over (stay on the character | go to the next).

    log_prob (B, T, L) or (T, L): score of frame t on character l. frames, chars (B,): valid lengths, default all.
    Returns integer frames per character, (B, L) or (L,): every character gets at least one, and they add up to the clip's
    frames. A clip with fewer frames than characters has no such path; its frames are spread evenly (some characters get 0).
    Runs on the CPU in NumPy, one vectorised step per frame.
    """
    if log_prob.dim() == 2:
        return monotonic_alignment_search(log_prob[None], frames, chars)[0]
    S = np.nan_to_num(log_prob.detach().cpu().double().numpy(), nan=-1e9, posinf=1e9, neginf=-1e9)
    B, T, L = S.shape
    nf = np.full(B, T) if frames is None else torch.as_tensor(frames).cpu().numpy().reshape(B)
    nl = np.full(B, L) if chars is None else torch.as_tensor(chars).cpu().numpy().reshape(B)
    Q, moved = np.full((B, L), -np.inf), np.zeros((T, B, L), bool)
    Q[:, 0] = S[:, 0, 0]
    for t in range(1, T):
        before = np.concatenate([np.full((B, 1), -np.inf), Q[:, :-1]], 1)
        moved[t] = before > Q
        Q = np.maximum(Q, before) + S[:, t]
    dur, rows = np.zeros((B, L), np.int64), np.arange(B)
    ok, at = (nl > 0) & (nf >= nl), np.maximum(nl - 1, 0)
    for t in range(T - 1, -1, -1):
        on = ok & (t < nf)
        dur[rows[on], at[on]] += 1
        at = at - (on & moved[t, rows, at])
    for b in np.where(~ok & (nl > 0))[0]:
        dur[b, :nl[b]] = np.diff(np.arange(nl[b] + 1) * nf[b] // nl[b])
    return torch.from_numpy(dur).to(log_prob.device)


class F5AlignedFlowTTS(MMDiTFlowTTS):
    """MMDiTFlowTTS whose frame tokens also hold the text at that point of the timeline: [x_t ; condition ; keep bit ; text].

    With cross-attention alone, a frame that is still pure noise has to guess where in the sentence it is, and at sampling
    the DiT skipped and repeated words. F5-TTS puts the characters on the frame grid (padded with filler tokens); here the
    encoder states are spread by the duration predictor's relative durations (align_text), in training and in sampling
    alike. The predictor learns from the clip's total length and, through the alignment, from the flow loss. If an aligner
    supplies `durations`, training aligns with those. Cross-attention stays for the fine detail.
    CFG: with the text dropped, every frame gets the learned `null_text_frame`.

    use_mas (Antalia-2 Mini): `align_proj` maps the clean frames into the space of the encoder states, monotonic alignment
    search over their similarity gives every character its whole number of frames, and training aligns with those. The
    duration predictor learns them directly. The alignment loss is the cross-entropy of picking the path's character for
    each frame among all characters of the clip: pulling pairs on the path together would alone make all vectors equal.
    """
    frame_text_input = True

    def __init__(self, c: ModelConfig):
        super().__init__(c)
        self.null_text_frame = nn.Parameter(torch.zeros(1, 1, c.text.dim))
        self.align_proj = nn.Linear(c.n_mels, c.text.dim) if c.use_mas else None
        if c.use_mas:
            nn.init.normal_(self.align_proj.weight, 0.0, 0.02); nn.init.zeros_(self.align_proj.bias)

    def align(self, H, text_mask, mel, mel_mask, drop):
        if self.align_proj is None:
            return None
        q, k = F.normalize(self.align_proj(mel).float(), dim=-1), F.normalize(H[:, 1:].float(), dim=-1)
        with torch.autocast(q.device.type, enabled=False):
            S = (q @ k.transpose(1, 2) - 1) / self.c.mas_tau                         # = -0.5 |q - k|^2 / tau for unit vectors
        S = S.masked_fill(~text_mask[:, None], -1e4)
        nf, nl = mel_mask.sum(1), text_mask.sum(1)
        dur = monotonic_alignment_search(S, nf, nl)
        frame = torch.arange(mel.shape[1], device=mel.device)[None, :, None]
        path = (frame >= dur.cumsum(1)[:, None]).sum(-1).clamp(max=text_mask.shape[1] - 1)
        nll = -S.log_softmax(-1).gather(-1, path[..., None])[..., 0]
        w = mel_mask & (~drop & (nl > 0) & (nf >= nl))[:, None]                      # not on text-dropped rows, nor without a path
        return dur, (nll * w).sum() / w.sum().clamp(min=1)

    def frame_text(self, H, dur, text_mask, mel_mask, drop=None):
        txt = align_text(H[:, 1:], dur, text_mask, mel_mask)
        if drop is None:
            return txt
        return torch.where(drop[:, None, None], self.null_text_frame.to(txt.dtype), txt)


# ==================================================================== model 4: Mimi-16 dual AR (control)
class DualARMimi16(nn.Module):
    """Frame-level causal trunk (12.5 Hz, 16 summed codebook embeddings, cross-attention to text) + depth transformer
    over the 16 codes of the next frame. Codebook 0's head has one extra class: end of speech (id MIMI_CODES).

    codes: (B, T, K) in 0..2047, code_mask (B, T). Text dropout (cond_drop) trains the unconditional model for CFG.
    """

    def __init__(self, c: ModelConfig):
        super().__init__()
        if c.ctc_weight:
            raise ValueError('ctc_weight is for the Mel models; dual_ar_mimi16 has no CTC head')
        if c.shortcut or c.use_mas:
            raise ValueError('shortcut and use_mas are for the flow models')
        self.c, d, K, dd = c, c.dim, c.n_codebooks, c.head_dim
        self.EOS, self.BOS = MIMI_CODES, MIMI_CODES + 1
        self.text_enc = TextEncoder(c.text, c.max_len, c.qk_norm, c.value_residual, c.canon)
        self.spk = nn.Embedding(c.n_speakers, d)
        self.code_emb = nn.ModuleList([nn.Embedding(MIMI_CODES + 2, d) for _ in range(K)])   # + EOS, BOS
        self.rope = Rotary(d // c.n_heads, c.max_len)
        canon = 'causal' if c.canon else None
        self.trunk = Stack(c.n_layers, d, c.n_heads, ctx_dim=c.text.dim, qk_norm=c.qk_norm, canon=canon,
                           value_residual=c.value_residual, mlp_ratio=c.mlp_ratio, mhc_lanes=c.mhc_lanes)
        self.norm = nn.RMSNorm(d)
        self.depth_in = nn.Linear(d, dd)
        self.depth_emb = nn.ModuleList([nn.Embedding(MIMI_CODES, dd) for _ in range(K - 1)])
        self.depth_pos = nn.Parameter(torch.zeros(1, K, dd))
        self.depth = Stack(c.head_layers, dd, c.head_heads, qk_norm=c.qk_norm, value_residual=c.value_residual,
                           mlp_ratio=c.mlp_ratio, canon=canon)
        self.depth_norm = nn.RMSNorm(dd)
        self.heads = nn.ModuleList([nn.Linear(dd, MIMI_CODES + (1 if k == 0 else 0), bias=False) for k in range(K)])
        init_weights(self, c.n_layers)

    def embed_frames(self, frames):
        return sum(self.code_emb[k](frames[..., k]) for k in range(self.c.n_codebooks))

    def trunk_states(self, frames, H, H_mask, speaker, caches=None, pos=0):
        x = self.embed_frames(frames) + self.spk(speaker)[:, None]
        return self.norm(self.trunk(x, caches, rope=self.rope, pos=pos, causal=True, ctx=H, ctx_mask=H_mask))

    def depth_logits(self, h, nxt):
        """h (N, d), nxt (N, K) teacher-forced codes -> list of K logits (N, V_k)."""
        K = self.c.n_codebooks
        z = self.depth_in(h)[:, None] + self.depth_pos
        prev = torch.stack([self.depth_emb[k](nxt[:, k]) for k in range(K - 1)], 1)
        z = z + F.pad(prev, (0, 0, 1, 0))
        z = self.depth_norm(self.depth(z, causal=True))
        return [self.heads[k](z[:, k]) for k in range(K)]

    def depth_decode(self, h, pick):
        """Incremental (KV-cached) depth pass for one frame. pick(k, logits (N, V_k)) -> codes (N,). Returns (N, K)."""
        K = self.c.n_codebooks
        base = self.depth_in(h)
        z = (base + self.depth_pos[:, 0])[:, None]
        caches, row = self.depth.new_caches(), []
        for k in range(K):
            zk = self.depth_norm(self.depth(z, caches, causal=True))[:, -1]
            tok = pick(k, self.heads[k](zk))
            row.append(tok)
            if k < K - 1:
                z = (base + self.depth_emb[k](tok) + self.depth_pos[:, k + 1])[:, None]
        return torch.stack(row, 1)

    def forward(self, text, text_mask, codes, code_mask, speaker, generator=None):
        c, K = self.c, self.c.n_codebooks
        B, T, _ = codes.shape
        drop = torch.rand(B, device=codes.device, generator=generator) < c.cond_drop
        H, H_mask = self.text_enc(text, text_mask, drop=drop)
        bos = torch.full((B, 1, K), self.BOS, dtype=codes.dtype, device=codes.device)
        h = self.trunk_states(torch.cat([bos, codes], 1), H, H_mask, speaker)       # (B, T+1, d): predicts frame t / EOS
        n = code_mask.sum(1)
        valid = F.pad(code_mask, (0, 1)) | (torch.arange(T + 1, device=codes.device)[None] == n[:, None])
        tgt = F.pad(codes, (0, 0, 0, 1))
        is_eos = torch.arange(T + 1, device=codes.device)[None] == n[:, None]
        hv, tv, ev = h[valid], tgt[valid], is_eos[valid]
        logits = self.depth_logits(hv, tv)
        w = torch.ones(K, device=codes.device); w[0] = c.cb0_weight
        losses = []
        for k in range(K):
            if k == 0:
                y = torch.where(ev, torch.full_like(tv[:, 0], self.EOS), tv[:, 0])
                losses.append(F.cross_entropy(logits[0].float(), y))
            else:                                                                   # no codes after EOS
                losses.append(F.cross_entropy(logits[k][~ev].float(), tv[~ev, k]) if bool((~ev).any())
                              else logits[k].sum() * 0)
        per_cb = torch.stack(losses)
        return dict(loss=(per_cb * w).sum() / w.sum(), per_cb=per_cb.detach())

    @torch.no_grad()
    def generate(self, text, text_mask, speaker, prompt_codes=None, max_frames=200, cfg_scale=2.0, temperature=0.8,
                 top_k=50, generator=None):
        """prompt_codes (B or 1, Tp, K): Mimi codes of a prompt (continuation). Returns list of (T_i, K) LongTensors.
        CFG runs the conditional and the text-dropped model as one doubled batch through trunk and depth."""
        c, K = self.c, self.c.n_codebooks
        B, dev = text.shape[0], text.device
        guided = cfg_scale != 1.0
        H, H_mask = self.text_enc(text, text_mask)
        if guided:
            Hu, Hu_mask = self.text_enc(text, text_mask, drop=torch.ones(B, dtype=torch.bool, device=dev))
            H, H_mask, spk = torch.cat([H, Hu]), torch.cat([H_mask, Hu_mask]), torch.cat([speaker, speaker])
        else:
            spk = speaker
        R = H.shape[0]
        frames = torch.full((R, 1, K), self.BOS, dtype=torch.long, device=dev)
        if prompt_codes is not None:
            frames = torch.cat([frames, prompt_codes.long().expand(B, -1, -1).repeat(R // B, 1, 1)], 1)
        caches = self.trunk.new_caches()
        h = self.trunk_states(frames, H, H_mask, spk, caches, 0)[:, -1]
        pos = frames.shape[1]

        def sample(logits, ban_eos=False):
            if guided:
                logits = logits[B:] + cfg_scale * (logits[:B] - logits[B:])
            logits = logits.float() / temperature
            if ban_eos:
                logits[:, self.EOS] = float('-inf')
            if top_k:
                v, ix = torch.topk(logits, min(top_k, logits.shape[-1]))
                return ix.gather(1, torch.multinomial(F.softmax(v, -1), 1, generator=generator))[:, 0]
            return torch.multinomial(F.softmax(logits, -1), 1, generator=generator)[:, 0]

        out, n_out = [], torch.full((B,), max_frames, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        for i in range(max_frames):
            eos = torch.zeros(B, dtype=torch.bool, device=dev)

            def pick(k, logits):
                nonlocal eos
                tok = sample(logits, ban_eos=(k == 0 and i == 0))
                if k == 0:
                    eos = tok == self.EOS
                    tok = tok.clamp(max=MIMI_CODES - 1)                     # a placeholder code; the frame is cut
                return tok.repeat(R // B)                                  # same code for the cond + uncond rows

            frame = self.depth_decode(h, pick)[:B]
            n_out = torch.where(eos & ~done, torch.full_like(n_out, i), n_out)
            done = done | eos
            out.append(frame)
            if bool(done.all()):
                break
            h = self.trunk_states(frame.repeat(R // B, 1)[:, None], H, H_mask, spk, caches, pos)[:, -1]
            pos += 1
        codes = torch.stack(out, 1)
        return [codes[b, :int(n_out[b])] for b in range(B)]


# ==================================================================== factory + optimiser split
MODELS = {'ar_flow': ARFlowTTS, 'mmdit_flow': MMDiTFlowTTS, 'f5_flow': F5AlignedFlowTTS, 'dual_ar_mimi16': DualARMimi16}


def build_model(kind, preset='small', **overrides):
    c = get_config(kind, preset, **overrides)
    return MODELS[kind](c)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def get_muon_param_groups(model, lr=3e-4, muon_lr=0.02, wd=0.1):
    """Split parameters for Muon + AdamW.

    Muon: the 2D weight of every `HiddenLinear` (attention q/k/v/o, cross-attention, SwiGLU, conformer pointwise).
    AdamW with weight decay: other matrices (embeddings, input/output projections, heads, AdaLN modulation, timestep
    MLPs) and convolution kernels. AdamW without decay: norms, biases, value-residual gates, learned vectors, and the
    lane-mixing parameters of LaneMix (M_res is a small 2D matrix, but not a hidden one: never Muon).
    Returns (muon_groups, adamw_groups), each a list of param-group dicts (with 'name' for logging).
    """
    muon, decay, no_decay, seen = [], [], [], set()
    for m in model.modules():
        for pname, p in m.named_parameters(recurse=False):
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if isinstance(m, HiddenLinear):
                muon.append(p)
            elif pname == 'weight' and isinstance(m, (nn.Linear, nn.Embedding, nn.Conv1d)):
                decay.append(p)
            else:                                            # norms, biases, gates, lane mixing, learned vectors
                no_decay.append(p)
    muon_groups = [dict(params=muon, lr=muon_lr, weight_decay=wd, name='muon_hidden')]
    adamw_groups = [dict(params=decay, lr=lr, weight_decay=wd, name='adamw_decay'),
                    dict(params=no_decay, lr=lr, weight_decay=0.0, name='adamw_no_decay')]
    return muon_groups, adamw_groups


def newton_schulz(G, steps=5):
    """Approximately the nearest semi-orthogonal matrix to G (quintic iteration from Muon)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.is_cuda else G.float()
    X = X / (X.norm() + 1e-7)
    tall = G.size(0) > G.size(1)
    if tall:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return (X.T if tall else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    """MomentUm Orthogonalized by Newton-schulz, for 2D hidden matrices only (same update as exp/lab.py)."""

    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0, nesterov=True):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov))

    def adjust(self, u, state):
        """Hook for subclasses: change the orthogonalised update before it is scaled and applied."""
        return u

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            for p in g['params']:
                if p.grad is None:
                    continue
                assert p.dim() == 2, 'Muon is for 2D hidden matrices'
                st = self.state[p]
                buf = st.setdefault('buf', torch.zeros_like(p.grad))
                buf.mul_(g['momentum']).add_(p.grad)
                u = self.adjust(newton_schulz(p.grad.add(buf, alpha=g['momentum']) if g['nesterov'] else buf), st)
                if g['weight_decay']:
                    p.mul_(1 - g['lr'] * g['weight_decay'])
                p.add_(u, alpha=-g['lr'] * max(1.0, p.size(0) / p.size(1)) ** 0.5)


class NorMuon(Muon):
    """Muon with a per-neuron step size. Each row of the orthogonalised update (one output neuron of a Linear) is divided
    by the root of its running mean square (EMA beta2, bias-corrected), so rows that keep getting small updates catch up.
    The result is scaled back to the Frobenius norm it had, so a learning rate tuned for Muon carries over unchanged."""

    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0, nesterov=True, beta2=0.95):
        super().__init__(params, lr, momentum, weight_decay, nesterov)
        self.beta2 = beta2

    def adjust(self, u, state):
        u, b = u.float(), self.beta2
        if 'v_row' not in state:
            state['v_row'], state['t'] = torch.zeros_like(u[:, :1]), 0
        state['t'] += 1
        state['v_row'].mul_(b).add_(u.pow(2).mean(dim=-1, keepdim=True), alpha=1 - b)
        w = u / ((state['v_row'] / (1 - b ** state['t'])).sqrt() + 1e-8)
        return w * (u.norm() / w.norm().clamp_min(1e-12))


HIDDEN_OPTS = {'muon': Muon, 'normuon': NorMuon}


def build_optimizers(model, lr=3e-4, muon_lr=0.02, wd=0.1, fused=False, opt='muon'):
    """[AdamW, Muon or NorMuon] over the split from get_muon_param_groups."""
    muon_groups, adamw_groups = get_muon_param_groups(model, lr, muon_lr, wd)
    adamw = torch.optim.AdamW(adamw_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)
    return [adamw, HIDDEN_OPTS[opt](muon_groups, lr=muon_lr, weight_decay=wd)]
