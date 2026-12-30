# YZ50 TTS lab: train many variants of the same text-to-speech model under one budget and score them the same way.
#
#   python lab.py --variant swiglu --data /content/data/alania --out /content/out
#
# Every variant reads Alania (text + Mimi codec tokens, same files as demo-day/02_pretrain) and differs from `base`
# in one thing, so a difference in the scores comes from that one thing.
# Score: validation NLL in bits per audio second (comparable across all 8-codebook variants, because every model here
# is an exact likelihood of the same codes), Whisper WER/CER on Freya-TR-Eval sentences, UTMOS naturalness, speed.
import os, sys, math, time, json, glob, argparse, wave, unicodedata
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

# ---------------------------------------------------------------- vocabulary (same as src/common.py)
PAD, BOS, SEP, EOS, MALE, FEMALE, ME = 0, 1, 2, 3, 4, 5, 6
CHARS = " abcçdefgğhıijklmnoöpqrsştuüvwxyzâîû0123456789.,?!'-:"
CHAR_BASE, AUDIO_BASE, N_CB_ALL, CB_SIZE = 16, 128, 8, 2048
SR, FRAME_RATE = 24000, 12.5
stoi = {c: CHAR_BASE + i for i, c in enumerate(CHARS)}
_MAP = str.maketrans({"’": "'", "‘": "'", "“": "", "”": "", '"': "", "–": "-", "—": "-", "…": "."})
def norm_text(s):
    s = unicodedata.normalize("NFC", s).replace("I", "ı").replace("İ", "i").lower().translate(_MAP)
    return " ".join("".join(c for c in s if c in stoi).split())
def encode_text(s): return [stoi[c] for c in norm_text(s)]

# frame layout: per-codebook vocabulary = 2048 codes + these
C_EOS, C_NONE, C_DPAD = 2048, 2049, 2050      # end of speech, "no code here" (zero vector), delay padding
C_VOCAB = 2051

# ---------------------------------------------------------------- variants
BASE = dict(layout='flat', n_layer=8, n_head=8, n_embd=512, mlp='gelu', norm='ln', pos='learned', qk_norm=False,
            bias=True, n_unique=0, n_cb=8, delay=False, depth_layers=0, depth_dim=256, cb0_weight=1.0, cb_loss=False,
            block=2048, batch=16, steps=6000, lr=1e-3, min_lr=1e-4, warmup=300, wd=0.1, data_files=20, seed=1337, dropout=0.0,
            order=None, docmask=False, text_drop=0.0, opt='adamw', muon_lr=0.02, n_evals=6)
FRAME = dict(layout='frame', block=512, batch=12)          # ~the same audio per step as flat 2048 x 16
VARIANTS = {
    'base':        {},                                                     # GPT-2 small body scaled down: the control
    # small changes inside the block
    'swiglu':      dict(mlp='swiglu'),                                     # gated MLP (LLaMA)
    'relu2':       dict(mlp='relu2'),                                      # squared ReLU (Primer)
    'rmsnorm':     dict(norm='rms'),
    'rope':        dict(pos='rope'),                                       # rotary positions instead of learned
    'qknorm':      dict(qk_norm=True),
    'modern':      dict(mlp='swiglu', norm='rms', pos='rope', qk_norm=True, bias=False),   # all of the above at once
    # loss
    'cbloss':      dict(cb_loss=True),                                     # softmax only over the codebook that comes next
    'cb0x3':       dict(cb_loss=True, cb0_weight=3.0),                     # weight Mimi's semantic codebook 3x
    # shape
    'deep':        dict(n_layer=16, n_embd=384, n_head=6),                 # same params, deeper and narrower
    'wide':        dict(n_layer=4, n_embd=704, n_head=11),                 # same params, shallower and wider
    'loop':        dict(n_unique=2),                                       # 2 blocks run 4 times: 8 layers of compute, 1/4 the params
    'loop_wide':   dict(n_unique=2, n_embd=1024, n_head=16),               # looped, with the params spent on width
    'repeat2':     dict(order=[0, 0, 1, 1, 2, 2, 3, 3]),                    # 4 blocks, each run twice in a row: same compute, half the params
    'loop_mid':    dict(order=[0, 1, 2, 1, 2, 1, 2, 3]),                    # own first and last block, middle pair looped 3 times
    'twice':       dict(order=[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]),  # all 8 blocks run twice: same params, 2x compute
    # training method
    'docmask':     dict(docmask=True),                                     # a sample sees only itself in a packed row, positions restart at 0
    'cfg':         dict(text_drop=0.1),                                    # hide text in 10% of samples -> classifier-free guidance at sampling
    'muon':        dict(opt='muon'),                                       # Muon for hidden matrices, AdamW for the rest
    # the codec side
    'cb4':         dict(n_cb=4),                                           # only Mimi's first 4 codebooks (half the tokens)
    # one position per audio frame instead of one per token (8x shorter sequences)
    'frame_par':   dict(FRAME),                                            # 8 codebooks predicted at once, independently
    'frame_delay': dict(FRAME, delay=True),                                # MusicGen delay pattern
    'frame_depth': dict(FRAME, depth_layers=2),                            # small depth transformer per frame (Moshi / RQ-Transformer)
    'frame_depth_modern': dict(FRAME, depth_layers=2, mlp='swiglu', norm='rms', pos='rope', qk_norm=True, bias=False),
    # data
    'data_1':      dict(data_files=1),                                     # ~3.6 h of speech (base uses 20 files = ~71 h)
    'data_5':      dict(data_files=5),                                     # ~18 h
    'data_100':    dict(data_files=100),                                   # all 356 h
    # round 2: does RoPE alone rescue the per-frame layouts? and do the winners add up?
    'frame_depth_rope': dict(FRAME, depth_layers=2, pos='rope'),
    'frame_delay_rope': dict(FRAME, delay=True, pos='rope'),
    'modern_cfg':  dict(mlp='swiglu', norm='rms', pos='rope', qk_norm=True, bias=False, text_drop=0.1),
    'modern_cfg_repeat2': dict(mlp='swiglu', norm='rms', pos='rope', qk_norm=True, bias=False, text_drop=0.1,
                               order=[0, 0, 1, 1, 2, 2, 3, 3]),
    'modern_cfg_3x': dict(mlp='swiglu', norm='rms', pos='rope', qk_norm=True, bias=False, text_drop=0.1, steps=18000),
    # round 3: everything that helped on its own, together
    'best':        dict(mlp='swiglu', norm='rms', pos='rope', qk_norm=True, bias=False, text_drop=0.1, opt='muon'),
    'best_3x':     dict(mlp='swiglu', norm='rms', pos='rope', qk_norm=True, bias=False, text_drop=0.1, opt='muon', steps=18000),
    'best_frame':  dict(FRAME, depth_layers=2, mlp='swiglu', norm='rms', pos='rope', qk_norm=True, bias=False, opt='muon'),
    # real vs synthetic pretraining data: the 'best' recipe, data folder chosen by exp/run_real_vs_synth.sh
    'best_real':   dict(mlp='swiglu', norm='rms', pos='rope', qk_norm=True, bias=False, text_drop=0.1, opt='muon', data_files=10 ** 6),
    'best_mix':    dict(mlp='swiglu', norm='rms', pos='rope', qk_norm=True, bias=False, text_drop=0.1, opt='muon', data_files=10 ** 6),
    # round 4: the winning recipe at v1's size (12 x 768, ~99M) on all 356 h, checkpoint every 2,000 steps
    'big':         dict(mlp='swiglu', norm='rms', pos='rope', qk_norm=True, bias=False, text_drop=0.1, opt='muon',
                        n_layer=12, n_embd=768, n_head=12, data_files=100, steps=30000, lr=6e-4, min_lr=6e-5, warmup=1000, n_evals=15),
    # round 5: big, continued on Alania + about 130 h of real YODAS3 speech that pauses like people (exp/queue/job_pretrain.sh)
    'big_nat':     dict(mlp='swiglu', norm='rms', pos='rope', qk_norm=True, bias=False, text_drop=0.1, opt='muon',
                        n_layer=12, n_embd=768, n_head=12, data_files=10 ** 6, steps=8000, lr=2e-4, min_lr=2e-5, warmup=200,
                        n_evals=16, save_every=2000, init='/content/in/big.pt'),
}

def get_cfg(name, **over):
    c = dict(BASE); c.update(VARIANTS[name]); c.update({k: v for k, v in over.items() if v is not None}); c['name'] = name
    return c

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
    def generate_padded(s, prompts, max_frames, temp, top_k, gen, cfg_scale=1.0, cfg_cb0=None, min_p=0.0, rep_penalty=1.0, rep_window=24):
        # Prompts of any length in one batch: left-padded, each row with its own positions and a mask over its padding,
        # so a row sees exactly what it would see alone. Same sampling rule and options as generate(). Returns (n_frames, K) arrays.
        K, B, dev = s.K, len(prompts), s.head.weight.device
        L = max(len(p) for p in prompts)
        pad = torch.tensor([L - len(p) for p in prompts], device=dev)
        x = torch.tensor([[PAD] * (L - len(p)) + list(p) for p in prompts], device=dev)
        ar = torch.arange(L, device=dev)
        pos = (ar[None] - pad[:, None]).clamp(min=0)
        keyok = ar[None] >= pad[:, None]                                            # (B, L)
        mask = (torch.ones(L, L, dtype=torch.bool, device=dev).tril()[None] & keyok[:, None, :]) | torch.eye(L, dtype=torch.bool, device=dev)[None]
        n_max = min(max_frames * K, s.c['block'] - L - 1) // K * K
        caches = s.trunk.new_caches()
        s0, s1, guide = cfg_scales(cfg_scale, cfg_cb0)
        clog = s.head(s.hidden(x, caches, pos, mask[:, None])[:, -1]).float()
        if guide:                                                                  # unconditional prompts are all [BOS, tag, SEP]
            ucaches = s.trunk.new_caches()
            ux = torch.tensor([[p[0], p[1], SEP] for p in prompts], device=dev)
            ulog = s.head(s.hidden(ux, ucaches, 0)[:, -1]).float()
        logits = guide_logits(clog, ulog if guide else None, s0)
        out = torch.zeros(B, n_max, dtype=torch.long, device=dev)
        done = torch.full((B,), n_max, dtype=torch.long, device=dev)
        for n in range(n_max):
            k = n % K; lo = AUDIO_BASE + k * CB_SIZE
            m = torch.full_like(logits, float('-inf')); m[:, lo:lo + CB_SIZE] = 0
            if k == 0 and n >= K: m[:, EOS] = 0
            if k == 0 and n and rep_penalty != 1.0: logits = penalize_seen(logits, out[:, :n:K][:, -rep_window:], rep_penalty)
            tok = sample_top(logits + m, temp, top_k, gen, min_p)
            done[(tok[:, 0] == EOS) & (done == n_max)] = n
            out[:, n] = tok[:, 0]
            if bool((done < n_max).all()): break
            keyok = torch.cat([keyok, torch.ones(B, 1, dtype=torch.bool, device=dev)], 1)
            p_new = (L + n - pad)[:, None]
            clog = s.head(s.hidden(tok, caches, p_new, keyok[:, None, None, :])[:, -1]).float()
            if guide: ulog = s.head(s.hidden(tok, ucaches, 3 + n)[:, -1]).float()
            logits = guide_logits(clog, ulog if guide else None, s0 if (n + 1) % K == 0 else s1)
        res = []
        for i in range(B):
            mm = int(done[i]) // K
            res.append(((out[i, :mm * K] - AUDIO_BASE).view(mm, K) % CB_SIZE).cpu().numpy())
        return res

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

# ---------------------------------------------------------------- model 2: one position per audio frame
class FrameLM(nn.Module):
    # Input at an audio position = sum of its K codebook embeddings. Text characters stay one position each.
    # Output: K heads at once (parallel / delay), or a small causal "depth" transformer over the K codebooks of the next frame.
    def __init__(s, c):
        super().__init__()
        s.c, d, s.K = c, c['n_embd'], c['n_cb']
        s.tok = nn.Embedding(AUDIO_BASE, d, padding_idx=PAD)
        s.cbe = nn.ModuleList([nn.Embedding(C_VOCAB, d, padding_idx=C_NONE) for _ in range(s.K)])
        s.wpe = nn.Embedding(c['block'], d) if c['pos'] == 'learned' else None
        if c['pos'] == 'rope':
            cos, sin = rope_tables(c['block'] + 64, d // c['n_head'])
            s.register_buffer('rc', cos, persistent=False); s.register_buffer('rs', sin, persistent=False)
        s.trunk = Trunk(c, d, c['n_layer'], c['n_head'], c['n_unique'], c['order'])
        if c['depth_layers']:
            dd = c['depth_dim']
            cd = dict(c, pos='learned')
            s.dproj = nn.Linear(d, dd)
            s.dpos = nn.Parameter(torch.zeros(s.K, dd))
            s.din = nn.ModuleList([nn.Embedding(C_VOCAB, dd, padding_idx=C_NONE) for _ in range(s.K - 1)])
            s.depth = Trunk(cd, dd, c['depth_layers'], 4)
            hd = dd
        else:
            hd = d
        s.heads = nn.ModuleList([nn.Linear(hd, CB_SIZE + 1, bias=False) for _ in range(s.K)])   # 2048 codes + EOS
        init_weights(s, c['n_layer'])
    def rope(s): return (s.rc, s.rs) if s.c['pos'] == 'rope' else None
    def embed(s, txt, codes, pos0=0):
        x = s.tok(txt)
        for k in range(s.K): x = x + s.cbe[k](codes[..., k])
        if s.wpe is not None: x = x + s.wpe(torch.arange(pos0, pos0 + txt.shape[1], device=txt.device))
        return x
    def depth_logits(s, h, nxt):
        # h: (N, d) trunk output, nxt: (N, K) codes of the frame being predicted (teacher forcing). Returns (N, K, 2049).
        N = h.shape[0]
        z = s.dproj(h).unsqueeze(1) + s.dpos.unsqueeze(0)                         # (N, K, dd)
        prev = [torch.zeros_like(z[:, 0])] + [s.din[k](nxt[:, k]) for k in range(s.K - 1)]
        z = z + torch.stack(prev, 1)
        z = s.depth(z)
        return torch.stack([s.heads[k](z[:, k]) for k in range(s.K)], 1)
    def loss(s, txt, codes, tgt, restricted=True):
        h = s.trunk(s.embed(txt, codes), s.rope())
        valid_pos = (tgt >= 0).any(-1)
        hv, tv = h[valid_pos], tgt[valid_pos]                                       # (N, d), (N, K)
        if s.c['depth_layers']:
            logits = s.depth_logits(hv, tv.clamp(min=0).masked_fill(tv < 0, C_NONE)).float()
        else:
            logits = torch.stack([s.heads[k](hv) for k in range(s.K)], 1).float()
        nll = F.cross_entropy(logits.reshape(-1, CB_SIZE + 1), tv.reshape(-1).clamp(min=-100), ignore_index=-100,
                              reduction='none').view(tv.shape)
        m = (tv >= 0).float()
        w = torch.ones(s.K, device=h.device); w[0] = s.c['cb0_weight']
        per_cb = (nll * m).sum(0).detach(); cnt = m.sum(0)
        return (nll * m * w).sum() / (m * w).sum(), per_cb, cnt

    @torch.no_grad()
    def generate(s, prompts, max_frames, temp, top_k, gen, cfg_scale=1.0):
        # (classifier-free guidance is implemented for the flat layout only; frame models ignore cfg_scale)
        K, B, dev = s.K, len(prompts), s.heads[0].weight.device
        delay = s.c['delay']
        txt = torch.tensor(prompts, device=dev); P = txt.shape[1]
        codes = torch.full((B, P, K), C_NONE, device=dev)
        caches = s.trunk.new_caches()
        h = s.trunk(s.embed(txt, codes), s.rope(), caches, 0)[:, -1]
        steps = min(max_frames + (K - 1 if delay else 0), s.c['block'] - P - 1)
        rows = []
        n_end = torch.full((B,), -1, dtype=torch.long, device=dev)                # frame index where EOS came (delay)
        finished = torch.zeros(B, dtype=torch.bool, device=dev)
        def sample(logits, allow_eos):
            logits = logits.float().clone()
            if not allow_eos: logits[:, CB_SIZE] = float('-inf')
            v, ix = torch.topk(logits / temp, top_k)
            return ix.gather(1, torch.multinomial(F.softmax(v, -1), 1, generator=gen))[:, 0]
        for t in range(steps):
            if s.c['depth_layers']:
                z = s.dproj(h) + s.dpos[0]
                row = torch.full((B, K), C_NONE, device=dev)
                zs = [z]
                for k in range(K):
                    zz = s.depth(torch.stack(zs, 1))[:, -1]
                    c_k = sample(s.heads[k](zz), allow_eos=(k == 0 and t > 0))
                    if k > 0: c_k = torch.where(row[:, 0] == C_EOS, C_DPAD, c_k)
                    row[:, k] = c_k
                    if k < K - 1: zs.append(s.dproj(h) + s.dpos[k + 1] + s.din[k](c_k.masked_fill(c_k == C_DPAD, C_NONE)))
            else:
                row = torch.stack([sample(s.heads[k](h), allow_eos=(k == 0 and t > 0)) for k in range(K)], 1)
                if delay:
                    for k in range(K):
                        pad = (t - k < 0) | ((n_end >= 0) & (t - k >= n_end))
                        if k > 0: row[:, k] = torch.where(pad | (row[:, k] == C_EOS), C_DPAD, row[:, k])
                    row[:, 0] = torch.where(n_end >= 0, C_DPAD, row[:, 0])
                    n_end = torch.where((n_end < 0) & (row[:, 0] == C_EOS), t, n_end)
                else:
                    row[:, 1:] = torch.where(row[:, :1] == C_EOS, C_DPAD, row[:, 1:])
            rows.append(row)
            if delay: finished = (n_end >= 0) & (t >= n_end + K - 1)
            else: finished = finished | (row[:, 0] == C_EOS)
            if bool(finished.all()): break
            inp = row.masked_fill(row == C_EOS, C_EOS)
            h = s.trunk(s.embed(torch.zeros(B, 1, dtype=torch.long, device=dev), inp.unsqueeze(1), P + t),
                        s.rope(), caches, P + t)[:, -1]
        A = torch.stack(rows, 1).cpu().numpy()                                     # (B, T, K)
        res = []
        for i in range(B):
            a = A[i]
            if delay:
                n = int(n_end[i]) if n_end[i] >= 0 else len(a) - (K - 1)
                n = max(0, min(n, len(a) - (K - 1)))
                fr = np.stack([a[np.arange(n) + k, k] for k in range(K)], 1) if n > 0 else np.zeros((0, K), int)
            else:
                e = np.where(a[:, 0] == C_EOS)[0]; n = int(e[0]) if len(e) else len(a)
                fr = a[:n]
            res.append(np.clip(fr, 0, CB_SIZE - 1))
        return res

def build_model(c): return FrameLM(c) if c['layout'] == 'frame' else FlatLM(c)

# ---------------------------------------------------------------- data
def load_samples(paths, K):
    # -> list of (header int array [BOS, tag, text..., SEP], codes (n, K) in 0..2047)
    out = []
    for p in paths:
        d = np.load(p); t, l = d['tokens'].astype(np.int64), d['lens']
        st = np.concatenate([[0], np.cumsum(l)[:-1]])
        for a, n in zip(st, l):
            q = t[a:a + n]
            j = int(np.argmax(q == SEP))
            au = q[j + 1:-1] - AUDIO_BASE
            m = len(au) // N_CB_ALL
            if m < 2: continue
            codes = (au[:m * N_CB_ALL].reshape(m, N_CB_ALL) % CB_SIZE)[:, :K]
            out.append((q[:j + 1], codes.astype(np.int16)))
    return out

def flat_seq(head, codes):
    K = codes.shape[1]
    au = (codes.astype(np.int64) + AUDIO_BASE + np.arange(K) * CB_SIZE).reshape(-1)
    return np.concatenate([head, au, [EOS]])

def frame_seq(head, codes, delay):
    # inputs txt (L,), cin (L, K); targets tgt (L, K): what position i+1 holds, -100 where nothing to learn
    K, n, H = codes.shape[1], codes.shape[0], len(head)
    if delay:
        P = n + K - 1
        A = np.full((P, K), C_DPAD, np.int64)
        for k in range(K): A[k:k + n, k] = codes[:, k]
        A[n, 0] = C_EOS
    else:
        A = np.concatenate([codes.astype(np.int64), np.full((1, K), C_DPAD)], 0); A[n, 0] = C_EOS
    L = H + len(A)
    txt = np.concatenate([head, np.zeros(len(A), np.int64)])
    cin = np.concatenate([np.full((H, K), C_NONE), A], 0)
    tgt = np.full((L, K), -100, np.int64)
    tgt[H - 1:L - 1] = np.where(A == C_DPAD, -100, A)
    return txt, cin, tgt

class Data:
    def __init__(s, c, samples, seed):
        s.c, s.samples, s.rng = c, samples, np.random.default_rng(seed)
        s.epoch, s.ptr, s.rows = 0, 0, None
        if c['layout'] == 'flat':
            s.seqs = [flat_seq(h, k) for h, k in samples]
            s.heads = [len(h) for h, _ in samples]
        else: s.seqs = [frame_seq(h, k, c['delay']) for h, k in samples]
        s.repack()
    def repack(s, fixed=False):
        Bk = s.c['block'] + 1
        order = np.arange(len(s.seqs)) if fixed else s.rng.permutation(len(s.seqs))
        flat = s.c['layout'] == 'flat'
        K = s.c['n_cb']
        rows, fill = [], Bk
        drop = s.c['text_drop'] if (flat and not fixed) else 0.0
        for i in order:
            q = s.seqs[i]
            if drop and s.rng.random() < drop: q = np.concatenate([q[:2], q[s.heads[i] - 1:]])   # [BOS, tag, SEP, audio, EOS]
            n = len(q) if flat else len(q[0])
            if n > Bk: continue
            if fill + n > Bk:
                rows.append(np.zeros(Bk, np.int64) if flat else
                            (np.zeros(Bk, np.int64), np.full((Bk, K), C_NONE, np.int64), np.full((Bk, K), -100, np.int64)))
                fill = 0
            r = rows[-1]
            if flat: r[fill:fill + n] = q
            else:
                for dst, src in zip(r, q): dst[fill:fill + n] = src
            fill += n
        s.rows = rows; s.ptr = 0
    def batch(s, dev, fixed_i=None):
        B = s.c['batch']
        if fixed_i is None:
            if s.ptr + B > len(s.rows): s.epoch += 1; s.repack()
            sel = s.rows[s.ptr:s.ptr + B]; s.ptr += B
        else:
            sel = s.rows[fixed_i:fixed_i + B]
        if s.c['layout'] == 'flat':
            xb = torch.from_numpy(np.stack(sel)).to(dev)
            x, y = xb[:, :-1], xb[:, 1:].clone()
            y[(y < AUDIO_BASE) & (y != EOS)] = -100
            return (x, y)
        txt = torch.from_numpy(np.stack([r[0] for r in sel])[:, :-1]).to(dev)
        cin = torch.from_numpy(np.stack([r[1] for r in sel])[:, :-1]).to(dev)
        tgt = torch.from_numpy(np.stack([r[2] for r in sel])[:, :-1]).to(dev)
        return (txt, cin, tgt)
    def audio_seconds(s):
        return sum(len(k) for _, k in s.samples) / FRAME_RATE

# ---------------------------------------------------------------- training
def newton_schulz(G, steps=5):
    # approximately the nearest orthogonal matrix to G (Muon's update direction)
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.is_cuda and torch.cuda.get_device_capability()[0] >= 8 else G.float()
    X = X / (X.norm() + 1e-7)
    tr = G.size(0) > G.size(1)
    if tr: X = X.T
    for _ in range(steps):
        A = X @ X.T; X = a * X + (b * A + c * A @ A) @ X
    return (X.T if tr else X).to(G.dtype)

class Muon(torch.optim.Optimizer):
    def __init__(s, params, lr=0.02, momentum=0.95, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))
    @torch.no_grad()
    def step(s, closure=None):
        for g in s.param_groups:
            for p in g['params']:
                if p.grad is None: continue
                st = s.state[p]
                if 'buf' not in st: st['buf'] = torch.zeros_like(p.grad)
                buf = st['buf']; buf.mul_(g['momentum']).add_(p.grad)
                u = newton_schulz(p.grad.add(buf, alpha=g['momentum']))
                if g['weight_decay']: p.mul_(1 - g['lr'] * g['weight_decay'])
                p.add_(u, alpha=-g['lr'] * max(1.0, p.size(0) / p.size(1)) ** 0.5)

def train(c, data_dir, out_dir, dev, log=print):
    torch.manual_seed(c['seed'])
    files = sorted(glob.glob(f'{data_dir}/train_*.npz'))[:c['data_files']]
    assert files, f'no train_*.npz in {data_dir}'
    tr = Data(c, load_samples(files, c['n_cb']), c['seed'])
    va = Data(c, load_samples([f'{data_dir}/val.npz'], c['n_cb']), 0); va.repack(fixed=True)
    model = build_model(c).to(dev)
    if c.get('init'):                       # fine-tune: start from saved weights (a lab checkpoint)
        model.load_state_dict({k: v.float() for k, v in torch.load(c['init'], map_location=dev, weights_only=False)['model'].items()})
        log(f"[{c['name']}] initial weights: {c['init']}")
    n_params = sum(p.numel() for p in model.parameters())
    emb = sum(p.numel() for n, p in model.named_parameters() if any(t in n for t in ('wte', 'wpe', 'tok.', 'cbe', 'heads', 'din')))
    log(f"[{c['name']}] params {n_params / 1e6:.1f}M (body {(n_params - emb) / 1e6:.1f}M) | train {tr.audio_seconds() / 3600:.1f} h, {len(tr.rows)} rows")
    fused = dev == 'cuda'
    hidden_ids = set()
    if c['opt'] == 'muon':      # Muon on the 2D weights inside the transformer blocks; embeddings, heads, norms stay on AdamW
        for mod in model.modules():
            if isinstance(mod, Block):
                for p in mod.parameters():
                    if p.dim() == 2: hidden_ids.add(id(p))
    params = list({id(p): p for p in model.parameters()}.values())
    decay = [p for p in params if p.dim() >= 2 and id(p) not in hidden_ids]; nodecay = [p for p in params if p.dim() < 2]
    opts = [torch.optim.AdamW([{'params': decay, 'weight_decay': c['wd']}, {'params': nodecay, 'weight_decay': 0.0}],
                              lr=c['lr'], betas=(0.9, 0.95), eps=1e-8, fused=fused)]
    if hidden_ids:
        opts.append(Muon([p for p in params if id(p) in hidden_ids], lr=c['muon_lr'], weight_decay=c['wd']))
    base_lr = [[g['lr'] for g in o.param_groups] for o in opts]
    bf16 = dev == 'cuda' and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler(enabled=(dev == 'cuda' and not bf16))
    def lr_at(i):
        if i < c['warmup']: return c['lr'] * (i + 1) / c['warmup']
        r = min(1.0, (i - c['warmup']) / max(1, c['steps'] - c['warmup']))
        return c['min_lr'] + 0.5 * (1 + math.cos(math.pi * r)) * (c['lr'] - c['min_lr'])
    def ac(): return torch.autocast(device_type='cuda' if dev == 'cuda' else 'cpu', dtype=amp_dtype if dev == 'cuda' else torch.bfloat16, enabled=dev == 'cuda')
    @torch.no_grad()
    def evaluate(nb=20):
        model.eval(); per, cnt = torch.zeros(c['n_cb'], device=dev), torch.zeros(c['n_cb'], device=dev)
        B = c['batch']
        for i in range(max(1, min(nb, math.ceil(len(va.rows) / B)))):        # a small val set (3 rows) still gets one batch
            with ac(): _, pc, cc = model.loss(*va.batch(dev, i * B), restricted=True)
            per += pc; cnt += cc
        model.train()
        cbl = (per / cnt.clamp(min=1)).tolist()
        # bits per audio second: sum over codebooks of mean nats per code, x frames per second, / ln 2
        return dict(val_cb=cbl, val_bits_per_s=sum(cbl) * FRAME_RATE / math.log(2), val_mean=float(np.mean(cbl)))
    hist, t0, seen, start = [], time.time(), 0, 0
    os.makedirs(out_dir, exist_ok=True)
    ck = f"{out_dir}/{c['name']}_resume.pt"
    if os.path.exists(ck):                      # resume after a lost session: weights, optimizers, data position, history
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st['model']); [o.load_state_dict(x) for o, x in zip(opts, st['opts'])]
        start, hist, seen = st['step'], st['hist'], st['seen']; tr.epoch, tr.ptr = st['epoch'], st['ptr']
        tr.rng = np.random.default_rng(c['seed'] + 1000 * tr.epoch); tr.repack(); tr.ptr = st['ptr']
        t0 -= st['minutes'] * 60
        log(f"[{c['name']}] resumed at step {start}")
    model.train(); recent = []
    for step in range(start, c['steps']):
        f = lr_at(step) / c['lr']
        for o, bl in zip(opts, base_lr):
            for g, l0 in zip(o.param_groups, bl): g['lr'] = l0 * f
        b = tr.batch(dev)
        with ac(): loss, _, cnt = model.loss(*b)
        for o in opts: o.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        for o in opts: scaler.unscale_(o)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts: scaler.step(o)
        scaler.update()
        seen += float(cnt[0]); recent.append(loss.item()); recent = recent[-50:]
        if c.get('save_every') and (step + 1) % c['save_every'] == 0:   # small bf16 snapshots for picking a step later
            torch.save(dict(model={k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}, cfg=c, step=step + 1),
                       f"{out_dir}/{c['name']}_step{step + 1:05d}.pt")
        if (step + 1) % 100 == 0:
            el = time.time() - t0
            log(f"[{c['name']}] step {step + 1}/{c['steps']} loss {np.mean(recent):.3f} gn {float(gn):.2f} | {el / 60:.1f} min | audio seen {seen / FRAME_RATE / 3600:.1f} h")
        if (step + 1) % max(1, c['steps'] // c.get('n_evals', 6)) == 0 or step + 1 == c['steps']:
            e = evaluate(); e.update(step=step + 1, train=float(np.mean(recent)), minutes=(time.time() - t0) / 60,
                                     audio_h=seen / FRAME_RATE / 3600)
            hist.append(e)
            torch.save(dict(model=model.state_dict(), opts=[o.state_dict() for o in opts], step=step + 1, hist=hist, seen=seen,
                            epoch=tr.epoch, ptr=tr.ptr, minutes=(time.time() - t0) / 60), ck + '.part'); os.replace(ck + '.part', ck)
            log(f"[{c['name']}] eval {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items() if k != 'val_cb'})}")
    torch.save(dict(model=model.state_dict(), cfg=c), f"{out_dir}/{c['name']}.pt")
    if os.path.exists(ck): os.remove(ck)
    return model, dict(params=n_params, body_params=n_params - emb, train_hours=tr.audio_seconds() / 3600,
                       train_minutes=(time.time() - t0) / 60, hist=hist)

# ---------------------------------------------------------------- scoring
def digits_to_words(n):
    ones = ['', 'bir', 'iki', 'üç', 'dört', 'beş', 'altı', 'yedi', 'sekiz', 'dokuz']
    tens = ['', 'on', 'yirmi', 'otuz', 'kırk', 'elli', 'altmış', 'yetmiş', 'seksen', 'doksan']
    if n == 0: return 'sıfır'
    out = []
    for val, name in ((10 ** 12, 'trilyon'), (10 ** 9, 'milyar'), (10 ** 6, 'milyon'), (1000, 'bin')):
        if n >= val:
            q, n = divmod(n, val)
            if not (val == 1000 and q == 1): out.append(digits_to_words(q))
            out.append(name)
    if n >= 100:
        q, n = divmod(n, 100)
        if q > 1: out.append(ones[q])
        out.append('yüz')
    if n >= 10: out.append(tens[n // 10]); n %= 10
    if n: out.append(ones[n])
    return ' '.join(out)

def normalize_tr(text):
    import re
    t = text.replace("İ", "i").replace("I", "ı").lower()
    t = re.sub(r"\d+", lambda m: digits_to_words(int(m.group(0))), t)
    t = re.sub(r"[^\wçğıöşü ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def preload_cuda_libs():
    # faster-whisper (CTranslate2) looks for CUDA 12 cuBLAS/cuDNN; on Colab they come from pip, so load them first
    import ctypes, site
    libs = [p for d in site.getsitepackages() for pat in ('nvidia/cublas/lib/libcublasLt.so.12', 'nvidia/cublas/lib/libcublas.so.12',
            'nvidia/cudnn/lib/libcudnn*.so.9') for p in sorted(glob.glob(f'{d}/{pat}'))]
    for _ in range(2):
        for p in libs:
            try: ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
            except OSError: pass

def generate_all(model, items, tag, temp, top_k, gen, cfg_scale, dev, batch=48, **sampler):
    # sampler: cfg_cb0, min_p, rep_penalty, rep_window (flat models only)
    # every sentence in a few padded batches (flat models), or one batch per text length (frame models, equal lengths only)
    prompts = [[BOS, tag] + encode_text(it['text']) + [SEP] for it in items]
    codes = [None] * len(items)
    amp = torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=dev == 'cuda' and torch.cuda.get_device_capability()[0] >= 8)
    with amp:
        if hasattr(model, 'generate_padded'):
            order = sorted(range(len(items)), key=lambda i: len(prompts[i]))
            for j in range(0, len(order), batch):
                ids = order[j:j + batch]
                for i, cd in zip(ids, model.generate_padded([prompts[i] for i in ids], int(15 * FRAME_RATE), temp, top_k, gen, cfg_scale, **sampler)): codes[i] = cd
        else:
            groups = {}
            for i, pr in enumerate(prompts): groups.setdefault(len(pr), []).append(i)
            for ids in groups.values():
                for i, cd in zip(ids, model.generate([prompts[i] for i in ids], int(15 * FRAME_RATE), temp, top_k, gen, cfg_scale, **sampler)): codes[i] = cd
    return codes

class Scorer:
    def __init__(s, dev, n_sent=50, whisper='large-v3'):
        import re
        from huggingface_hub import hf_hub_download
        from transformers import MimiModel
        s.dev = dev
        p = hf_hub_download('freyavoice/freya-tr-eval', 'freya_tr_eval.jsonl', repo_type='dataset')
        items = [json.loads(l) for l in open(p, encoding='utf-8')]
        step = max(1, len(items) // n_sent)
        s.items = items[2::step][:n_sent]                     # offset 2: not the 99 sentences v2_2 picks with (every 5th from 0)
        s.mimi = MimiModel.from_pretrained('kyutai/mimi').to(dev).eval()
        preload_cuda_libs()
        from faster_whisper import WhisperModel
        s.judge = WhisperModel(whisper, device=dev, compute_type='float16' if dev == 'cuda' else 'int8')
        try:
            s.utmos = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True).to(dev).eval()
        except Exception as e:
            print('UTMOS not available:', repr(e)[:200]); s.utmos = None
    @torch.no_grad()
    def decode(s, codes):
        if len(codes) < 2: return np.zeros(SR // 10, np.float32)
        x = torch.tensor(codes.T[None].astype(np.int64), device=s.dev)
        return s.mimi.decode(x).audio_values[0, 0].float().cpu().numpy()
    def transcribe(s, a):
        from scipy.signal import resample_poly
        a8 = resample_poly(a.astype(np.float32), 1, 3)              # 24k -> 8k (Freya protocol), -> 16k
        a16 = resample_poly(a8, 2, 1).astype(np.float32)
        segs, _ = s.judge.transcribe(a16, language='tr', beam_size=5)
        return ' '.join(x.text for x in segs).strip()
    @torch.no_grad()
    def mos(s, wavs):
        if s.utmos is None: return float('nan')
        from scipy.signal import resample_poly
        v = []
        for a in wavs:
            x = torch.tensor(resample_poly(a, 2, 3).astype(np.float32), device=s.dev)[None]
            v.append(float(s.utmos(x, 16000)))
        return float(np.mean(v))
    def score(s, model, c, out_dir, tag=MALE, temp=0.8, top_k=80, seed=0, cfg_scale=1.0, suffix=''):
        from jiwer import wer, cer
        model.eval()
        gen = torch.Generator(device=s.dev).manual_seed(seed)
        t0 = time.time()
        codes = generate_all(model, s.items, tag, temp, top_k, gen, cfg_scale, s.dev)
        gen_s = time.time() - t0
        wavs = [s.decode(cd) for cd in codes]
        audio_s = sum(len(cd) for cd in codes) / FRAME_RATE
        refs = [normalize_tr(it['text']) for it in s.items]
        hyps = [normalize_tr(s.transcribe(a)) or '-' for a in wavs]
        no_eos = sum(len(cd) >= int(15 * FRAME_RATE) - 1 for cd in codes)
        os.makedirs(f'{out_dir}/wav', exist_ok=True)
        nm = c['name'] + suffix
        for i in range(3): save_wav(f"{out_dir}/wav/{nm}_{i}.wav", wavs[i])
        amp = torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=s.dev == 'cuda' and torch.cuda.get_device_capability()[0] >= 8)
        with amp:
            demo = model.generate([[BOS, tag] + encode_text('Merhaba, bu ses sıfırdan eğitilmiş küçük bir modelden geliyor.') + [SEP]],
                                  int(15 * FRAME_RATE), temp, top_k, gen, cfg_scale)[0]
        save_wav(f"{out_dir}/wav/{nm}_demo.wav", s.decode(demo))
        return dict(wer=wer(refs, hyps), cer=cer(refs, hyps), utmos=s.mos(wavs), n=len(refs), no_eos=no_eos,
                    gen_rtf=gen_s / max(audio_s, 1e-6), mean_len_s=audio_s / len(codes),
                    examples=[dict(ref=r, hyp=h) for r, h in list(zip(refs, hyps))[:5]])

def save_wav(path, a, sr=SR):
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())

# ---------------------------------------------------------------- main
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', nargs='+', required=True)
    ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int); ap.add_argument('--data_files', type=int)
    ap.add_argument('--n_sent', type=int, default=100); ap.add_argument('--no_score', action='store_true')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--rescore', action='store_true', help='score saved {out}/{variant}.pt again (finalists): --n_sent, --seeds, --cfg')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0]); ap.add_argument('--cfg', type=float, nargs='+', default=[1.0])
    a = ap.parse_args()
    if a.rescore:
        scorer, path = Scorer(a.device, a.n_sent), f'{a.out}/rescore.json'
        out = json.load(open(path)) if os.path.exists(path) else {}
        for v in a.variant:
            ck = torch.load(f'{a.out}/{v}.pt', map_location=a.device, weights_only=False)
            model = build_model(ck['cfg']).to(a.device); model.load_state_dict(ck['model'])
            for g in a.cfg:
                for sd in a.seeds:
                    key = f'{v}|cfg{g}|seed{sd}|n{a.n_sent}'
                    if key in out: continue
                    r = scorer.score(model, ck['cfg'], a.out, seed=sd, cfg_scale=g, suffix=f'_r{g}_{sd}')
                    out[key] = {k: r[k] for k in ('wer', 'cer', 'utmos', 'no_eos', 'mean_len_s', 'gen_rtf')}
                    print(f"[{v}] rescore cfg {g} seed {sd}: WER {r['wer']:.1%} CER {r['cer']:.1%} UTMOS {r['utmos']:.2f}", flush=True)
                    json.dump(out, open(path, 'w'), indent=1)
            del model; torch.cuda.empty_cache() if a.device == 'cuda' else None
        sys.exit(0)
    if a.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    os.makedirs(a.out, exist_ok=True)
    res_path = f'{a.out}/results.json'
    scorer = None
    for v in a.variant:
        res = json.load(open(res_path)) if os.path.exists(res_path) else {}
        if v in res and 'score' in res[v]: print('done already:', v); continue
        c = get_cfg(v, steps=a.steps, data_files=a.data_files)
        logf = open(f'{a.out}/{v}.log', 'a')
        def log(m): print(m, flush=True); logf.write(m + '\n'); logf.flush()
        model, info = train(c, a.data, a.out, a.device, log)
        r = dict(cfg=c, **info)
        if not a.no_score:
            import gc; gc.collect()
            if a.device == 'cuda': torch.cuda.empty_cache()           # give the training memory back before Whisper loads (it allocates outside torch)
            if scorer is None: scorer = Scorer(a.device, a.n_sent)
            r['score'] = scorer.score(model, c, a.out)
            log(f"[{v}] score WER {r['score']['wer']:.1%} CER {r['score']['cer']:.1%} UTMOS {r['score']['utmos']:.2f} no-EOS {r['score']['no_eos']}")
            if c['text_drop'] > 0:
                for sc in (1.5, 2.0, 3.0):
                    r[f'score_cfg{sc}'] = q = scorer.score(model, c, a.out, cfg_scale=sc, suffix=f'_cfg{sc}')
                    log(f"[{v}] cfg {sc}: WER {q['wer']:.1%} CER {q['cer']:.1%} UTMOS {q['utmos']:.2f} no-EOS {q['no_eos']}")
        res = json.load(open(res_path)) if os.path.exists(res_path) else {}
        res[v] = r
        json.dump(res, open(res_path + '.part', 'w'), ensure_ascii=False, indent=1); os.replace(res_path + '.part', res_path)
        del model
        if a.device == 'cuda': torch.cuda.empty_cache()
