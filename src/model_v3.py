# Model of TTS v3 (the exp/lab.py architecture: RoPE, SwiGLU, RMSNorm, QK-norm, trained with Muon and 10% text dropout).
# Copied from exp/lab.py (building blocks + FlatLM) so the app loads v3 checkpoints without the training code.
# Keep it in step with exp/lab.py (tests/test_bench.py checks this).
import math, torch, torch.nn as nn
import torch.nn.functional as F
PAD, BOS, SEP, EOS = 0, 1, 2, 3
AUDIO_BASE, CB_SIZE = 128, 2048
# ---------------------------------------------------------------- building blocks
def make_norm(c, d): return nn.LayerNorm(d, bias=c['bias']) if c['norm'] == 'ln' else nn.RMSNorm(d)

def rope_tables(T, hd, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2).float() / hd))
    f = torch.outer(torch.arange(T).float(), inv)
    return f.cos(), f.sin()
def apply_rope(x, cos, sin):                      # x: (B, H, T, hd), cos/sin: (T, hd/2)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)

class Attn(nn.Module):
    def __init__(s, c, d, nh):
        super().__init__()
        s.qkv, s.proj = nn.Linear(d, 3 * d, bias=c['bias']), nn.Linear(d, d, bias=c['bias']); s.proj.RESID = True
        s.nh, s.rope, s.drop = nh, c['pos'] == 'rope', c['dropout']
        s.qn = nn.RMSNorm(d // nh) if c['qk_norm'] else None
        s.kn = nn.RMSNorm(d // nh) if c['qk_norm'] else None
    def forward(s, x, rope, cache, pos0, mask=None):
        # pos0: int offset, or a (B, T) tensor of positions (packed rows with per-sample positions). mask: (B, 1, T, T) bool
        B, T, C = x.shape
        q, k, v = s.qkv(x).view(B, T, 3, s.nh, C // s.nh).permute(2, 0, 3, 1, 4)
        if s.qn is not None: q, k = s.qn(q), s.kn(k)
        if s.rope:
            if torch.is_tensor(pos0): cos, sin = rope[0][pos0].unsqueeze(1).to(q.dtype), rope[1][pos0].unsqueeze(1).to(q.dtype)
            else: cos, sin = rope[0][pos0:pos0 + T].to(q.dtype), rope[1][pos0:pos0 + T].to(q.dtype)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if 'k' in cache: k, v = torch.cat([cache['k'], k], 2), torch.cat([cache['v'], v], 2)
            cache['k'], cache['v'] = k, v
        if mask is not None:                       # mask: (B, 1, T, keys) bool, True = may attend
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            return s.proj(y.transpose(1, 2).reshape(B, T, C))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1, dropout_p=s.drop if s.training else 0.0)
        return s.proj(y.transpose(1, 2).reshape(B, T, C))

class MLP(nn.Module):
    def __init__(s, c, d):
        super().__init__()
        s.kind = c['mlp']
        if s.kind == 'swiglu':
            h = int(round(8 * d / 3 / 64)) * 64                    # same parameter count as a 4d GELU MLP
            s.w1, s.w3 = nn.Linear(d, h, bias=c['bias']), nn.Linear(d, h, bias=c['bias'])
        else:
            h = 4 * d; s.w1 = nn.Linear(d, h, bias=c['bias'])
        s.w2 = nn.Linear(h, d, bias=c['bias']); s.w2.RESID = True
    def forward(s, x):
        if s.kind == 'swiglu': return s.w2(F.silu(s.w1(x)) * s.w3(x))
        if s.kind == 'relu2': return s.w2(F.relu(s.w1(x)).square())
        return s.w2(F.gelu(s.w1(x), approximate='tanh'))

class Block(nn.Module):
    def __init__(s, c, d, nh):
        super().__init__()
        s.n1, s.attn, s.n2, s.mlp = make_norm(c, d), Attn(c, d, nh), make_norm(c, d), MLP(c, d)
    def forward(s, x, rope, cache, pos0, mask=None):
        x = x + s.attn(s.n1(x), rope, cache, pos0, mask)
        return x + s.mlp(s.n2(x))

class Trunk(nn.Module):
    # n_unique < n_layer: a looped transformer. The same n_unique blocks run n_layer / n_unique times;
    # a learned vector tells the shared blocks which pass they are on.
    # order: explicit list of which block runs at each step (e.g. [0,0,1,1] = every block twice); a learned vector per step
    # tells a block that runs more than once which time it is.
    def __init__(s, c, d, L, nh, n_unique=0, order=None):
        super().__init__()
        if order is None:
            nu = n_unique or L
            order = [i % nu for i in range(L)]
        s.order = list(order)
        nb = max(s.order) + 1
        s.blocks = nn.ModuleList([Block(c, d, nh) for _ in range(nb)])
        s.step_emb = nn.Parameter(torch.zeros(len(s.order), d)) if nb < len(s.order) else None
        s.nf = make_norm(c, d)
    def forward(s, x, rope=None, caches=None, pos0=0, mask=None):
        for j, i in enumerate(s.order):
            if s.step_emb is not None: x = x + s.step_emb[j]
            x = s.blocks[i](x, rope, None if caches is None else caches[j], pos0, mask)
        return s.nf(x)
    def new_caches(s): return [dict() for _ in s.order]

def init_weights(model, n_layer):
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            std = 0.02 * (2 * n_layer) ** -0.5 if getattr(m, 'RESID', False) else 0.02
            nn.init.normal_(m.weight, 0.0, std)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.padding_idx is not None:
                with torch.no_grad(): m.weight[m.padding_idx].zero_()

# ---------------------------------------------------------------- sampling helpers (identical in exp/lab.py and src/model_v3.py)
def cfg_scales(cfg_scale, cfg_cb0):
    # (scale on codebook 0 + EOS, scale on the other codebooks, is the text-free pass needed at all)
    s0 = cfg_scale if cfg_cb0 is None else cfg_cb0
    return s0, cfg_scale, s0 != 1.0 or cfg_scale != 1.0
def guide_logits(cond, uncond, scale): return uncond + scale * (cond - uncond) if scale != 1.0 else cond
def penalize_seen(logits, seen, pen):
    # soft repetition penalty on the columns seen: (B, m) of logits: (B, V). Usual rule: divide if > 0, multiply if < 0
    g = logits.gather(1, seen)
    return logits.scatter(1, seen, torch.where(g > 0, g / pen, g * pen))
def sample_top(logits, temp, top_k, gen, min_p=0.0):
    # top-k, then min-p: drop tokens with prob < min_p * max prob (the best one always stays). Returns (B, 1) columns
    v, ix = torch.topk(logits / temp, top_k)                       # sorted, so column 0 is the best token
    if min_p > 0:
        drop = v < v[:, :1] + math.log(min_p); drop[:, 0] = False  # same test on log-probabilities
        v = v.masked_fill(drop, float('-inf'))
    return ix.gather(1, torch.multinomial(F.softmax(v, -1), 1, generator=gen))

# ---------------------------------------------------------------- model 1: one token per position (the v1 design)
class FlatLM(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c, d, s.K = c, c['n_embd'], c['n_cb']
        s.V = AUDIO_BASE + s.K * CB_SIZE
        s.wte = nn.Embedding(s.V, d)
        s.wpe = nn.Embedding(c['block'], d) if c['pos'] == 'learned' else None
        if c['pos'] == 'rope':
            cos, sin = rope_tables(c['block'] + 64, d // c['n_head'])
            s.register_buffer('rc', cos, persistent=False); s.register_buffer('rs', sin, persistent=False)
        s.trunk = Trunk(c, d, c['n_layer'], c['n_head'], c['n_unique'], c['order'])
        s.head = nn.Linear(d, s.V, bias=False)
        init_weights(s, c['n_layer'])
        s.wte.weight = s.head.weight
    def rope(s): return (s.rc, s.rs) if s.c['pos'] == 'rope' else None
    def hidden(s, idx, caches=None, pos0=0, mask=None):
        x = s.wte(idx)
        if s.wpe is not None:
            x = x + s.wpe(pos0 if torch.is_tensor(pos0) else torch.arange(pos0, pos0 + idx.shape[1], device=idx.device))
        return s.trunk(x, s.rope(), caches, pos0, mask)
    def loss(s, x, y, restricted=False):
        # y: next token, -100 where there is no loss (text). Returns mean loss and summed NLL (nats) per codebook.
        # restricted: score with the softmax over the next codebook only (what sampling uses), so bits compare across layouts
        if s.c['docmask']:
            # every BOS starts a new sample: positions restart there and attention stops at the sample's edge
            doc = torch.cumsum((x == BOS).long(), 1)
            ar = torch.arange(x.shape[1], device=x.device).expand_as(x)
            start = torch.cummax(torch.where(x == BOS, ar, torch.zeros_like(ar)), 1).values
            pos = ar - start
            causal = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device).tril()
            mask = (doc.unsqueeze(2) == doc.unsqueeze(1)) & causal
            h = s.hidden(x, None, pos, mask.unsqueeze(1))
        else:
            h = s.hidden(x)
        K, valid = s.K, y >= 0
        cb = torch.where(y == EOS, 0, (y - AUDIO_BASE).clamp(min=0) // CB_SIZE).clamp(max=K - 1)
        if s.c['cb_loss'] or restricted:
            # softmax over the 2048 codes of the codebook that comes next (+ EOS on codebook 0) instead of all 16k tokens
            hv, yv, cv = h[valid], y[valid], cb[valid]
            full = s.head(hv).float()                                                  # (N, V)
            lo = AUDIO_BASE + cv * CB_SIZE
            idx = lo.unsqueeze(1) + torch.arange(CB_SIZE, device=x.device)             # columns of the next codebook
            eos = torch.where(cv == 0, full[:, EOS], torch.full_like(full[:, EOS], -1e4)).unsqueeze(1)
            logits = torch.cat([full.gather(1, idx), eos], 1)
            tgt = torch.where(yv == EOS, CB_SIZE, yv - lo)
            nll = F.cross_entropy(logits, tgt, reduction='none')
        else:
            logits = s.head(h[valid]).float()
            nll = F.cross_entropy(logits, y[valid], reduction='none')
            cv = cb[valid]
        w = torch.where(cv == 0, s.c['cb0_weight'], 1.0)
        per_cb = torch.zeros(K, device=x.device).index_add_(0, cv, nll.detach())
        cnt = torch.zeros(K, device=x.device).index_add_(0, cv, torch.ones_like(nll))
        return (nll * w).sum() / w.sum(), per_cb, cnt

    @torch.no_grad()
    def generate(s, prompts, max_frames, temp, top_k, gen, cfg_scale=1.0, cfg_cb0=None, min_p=0.0, rep_penalty=1.0, rep_window=24):
        # prompts: list of equal-length [BOS, tag, text..., SEP]. Returns list of (n_frames, K) code arrays.
        # cfg_scale > 1: classifier-free guidance, logits = uncond + scale * (cond - uncond); uncond prompt = [BOS, tag, SEP]
        # cfg_cb0: own scale for codebook 0 (words + EOS), cfg_scale then steers only codebooks 1..K-1 (sound); None = one scale
        # min_p: see sample_top. rep_penalty > 1: codebook 0 tokens of the last rep_window frames get less likely (against loops)
        K, B = s.K, len(prompts)
        caches = s.trunk.new_caches()
        x = torch.tensor(prompts, device=s.head.weight.device)
        P = x.shape[1]
        n_max = min(max_frames * K, s.c['block'] - P - 1) // K * K
        s0, s1, guide = cfg_scales(cfg_scale, cfg_cb0)
        if guide:
            ucaches = s.trunk.new_caches()
            ux = torch.tensor([[p[0], p[1], SEP] for p in prompts], device=x.device)
            ulog = s.head(s.hidden(ux, ucaches, 0)[:, -1]).float()
        clog = s.head(s.hidden(x, caches, 0)[:, -1]).float()
        logits = guide_logits(clog, ulog if guide else None, s0)
        out = torch.zeros(B, n_max, dtype=torch.long, device=x.device)
        done = torch.full((B,), n_max, dtype=torch.long, device=x.device)
        for n in range(n_max):
            k = n % K; lo = AUDIO_BASE + k * CB_SIZE
            mask = torch.full_like(logits, float('-inf')); mask[:, lo:lo + CB_SIZE] = 0
            if k == 0 and n >= K: mask[:, EOS] = 0
            if k == 0 and n and rep_penalty != 1.0: logits = penalize_seen(logits, out[:, :n:K][:, -rep_window:], rep_penalty)
            tok = sample_top(logits + mask, temp, top_k, gen, min_p)
            done[(tok[:, 0] == EOS) & (done == n_max)] = n
            out[:, n] = tok[:, 0]
            if bool((done < n_max).all()): break
            clog = s.head(s.hidden(tok, caches, P + n)[:, -1]).float()
            if guide: ulog = s.head(s.hidden(tok, ucaches, 3 + n)[:, -1]).float()
            logits = guide_logits(clog, ulog if guide else None, s0 if (n + 1) % K == 0 else s1)
        res = []
        for i in range(B):
            m = int(done[i]) // K
            res.append(((out[i, :m * K] - AUDIO_BASE).view(m, K) % CB_SIZE).cpu().numpy())
        return res

# ---------------------------------------------------------------- fast CPU sampler for one sentence
@torch.inference_mode()
def generate_fast(m, prompt, max_frames, temp, top_k, gen, cfg_scale=1.0, on_step=None,
                  cfg_cb0=None, min_p=0.0, rep_penalty=1.0, rep_window=24):
    # Same sampling rule and options as FlatLM.generate. Differences: both guidance passes run as one batch (the short text-free prompt
    # is left-padded, positions and mask per row), the KV cache is preallocated, and only the logits of the next codebook are computed.
    K, P = m.K, len(prompt)
    n_max = min(max_frames * K, m.c['block'] - P - 1) // K * K; tot = P + n_max
    s0, s1, guide = cfg_scales(cfg_scale, cfg_cb0); B = 2 if guide else 1; pad = P - 3
    blocks = [m.trunk.blocks[i] for i in m.trunk.order]; nh = blocks[0].attn.nh; d = m.c['n_embd']; hd = d // nh
    ks = torch.zeros(len(blocks), B, nh, tot, hd); vs = torch.zeros_like(ks)
    rows, ar, ok = [prompt], torch.arange(tot), torch.ones(B, tot, dtype=torch.bool)
    pos = [ar]
    if guide:
        rows.append([PAD] * pad + [prompt[0], prompt[1], SEP]); pos.append((ar - pad).clamp(min=0)); ok[1, :pad] = False
    pos = torch.stack(pos); cos, sin = m.rc[pos][:, None], m.rs[pos][:, None]
    W = m.wte.weight
    def step(idx, p):
        T = idx.shape[1]; x = m.wte(idx); c, s = cos[:, :, p:p + T], sin[:, :, p:p + T]
        mask = ok[:, None, None, :p + T]
        if T > 1:                                                      # padded rows look at themselves, so softmax is never empty
            mask = (mask & torch.ones(T, p + T, dtype=torch.bool).tril(p)) | torch.eye(T, p + T, dtype=torch.bool)
        for l, b in enumerate(blocks):
            q, k, v = b.attn.qkv(b.n1(x)).view(B, T, 3, nh, hd).permute(2, 0, 3, 1, 4)
            ks[l, :, :, p:p + T] = apply_rope(b.attn.kn(k), c, s); vs[l, :, :, p:p + T] = v
            y = F.scaled_dot_product_attention(apply_rope(b.attn.qn(q), c, s), ks[l, :, :, :p + T], vs[l, :, :, :p + T], attn_mask=mask)
            x = x + b.attn.proj(y.transpose(1, 2).reshape(B, T, d)); x = x + b.mlp(b.n2(x))
        return m.trunk.nf(x[:, -1])
    h, out = step(torch.tensor(rows), 0), []
    for n in range(n_max):
        lo = AUDIO_BASE + n % K * CB_SIZE; eos = int(n % K == 0 and n >= K)
        lg = F.linear(h, W[lo:lo + CB_SIZE])
        if eos: lg = torch.cat([F.linear(h, W[EOS:EOS + 1]), lg], 1)
        if guide: lg = guide_logits(lg[:1], lg[1:], s0 if n % K == 0 else s1)
        if n and n % K == 0 and rep_penalty != 1.0: lg = penalize_seen(lg, torch.tensor([out[::K][-rep_window:]]) + eos, rep_penalty)
        t = sample_top(lg, temp, top_k, gen, min_p).item() - eos
        if t < 0: break
        out.append(t)
        if on_step and n % 40 == 0: on_step(n)
        if n + 1 < n_max: h = step(torch.full((B, 1), lo + t), P + n)
    k = len(out) // K
    return torch.tensor(out[:k * K]).view(k, K).numpy()

def to_int8(m):
    # 8-bit weights for the transformer blocks (the embedding, also the output layer, stays fp32)
    from torch.ao.quantization import quantize_dynamic, per_channel_dynamic_qconfig
    have = torch.backends.quantized.supported_engines
    torch.backends.quantized.engine = next(e for e in ('x86', 'fbgemm', 'qnnpack') if e in have)
    m.trunk = quantize_dynamic(m.trunk, {nn.Linear: per_channel_dynamic_qconfig})
    return m
