"""Weight-space programming for FlatLM checkpoints (exp/lab.py, 'big' family): edit a model by arithmetic on its weights.

Everything here works on plain state dicts (name -> tensor), computes in fp32 on the CPU and returns a new state dict;
inputs are never modified. A "delta" (task vector) is target - base, name by name.

FlatLM ties head.weight to wte.weight, and checkpoints store both names. Every merge works on wte.weight alone and
returns the *same tensor* under both names, so the two cannot drift apart.

wte rows:  [0:128] special tokens + characters | [128:2176] cb0, Mimi's semantic codebook | [2176:] cb1..7, acoustic detail
"""
import os, re
import torch

EMB, HEAD = 'wte.weight', 'head.weight'
AUDIO_BASE, CB_SIZE, N_CB = 128, 2048, 8                      # same numbers as exp/lab.py
TEXT, CB0, CB_REST = slice(0, AUDIO_BASE), slice(AUDIO_BASE, AUDIO_BASE + CB_SIZE), slice(AUDIO_BASE + CB_SIZE, None)
DOT_LINEAR, EPS = 0.9995, 1e-8

# ---------------------------------------------------------------- small helpers
def block_of(name):
    m = re.search(r'(?:^|\.)blocks\.(\d+)\.', name)
    return int(m.group(1)) if m else None

def n_blocks(sd): return 1 + max((b for b in map(block_of, sd) if b is not None), default=-1)

def sublayer_of(name):
    # QK-norm gains sit inside attn but are norms, so they are counted as norms
    if re.search(r'\.(n1|n2|nf|qn|kn)\.', name): return 'norm'
    return 'attn' if '.attn.' in name else 'mlp' if '.mlp.' in name else 'other'

def tied(sd): return EMB in sd and HEAD in sd

def keys(sd): return sorted(k for k in sd if not (k == HEAD and tied(sd)))          # each weight once, fixed order

def _check(*sds):
    for sd in sds:
        if set(sd) != set(sds[0]): raise KeyError(f'state dicts differ: {sorted(set(sd) ^ set(sds[0]))[:4]}')
        if tied(sd) and sd[EMB] is not sd[HEAD] and not torch.equal(sd[EMB], sd[HEAD]):
            raise ValueError('wte.weight and head.weight differ: not a tied FlatLM checkpoint')

def _retie(out, like):
    if tied(like): out[HEAD] = out[EMB]
    return out

def _map(fn, first, *rest):
    _check(first, *rest)
    return _retie({k: fn(*(sd[k].float() for sd in (first, *rest))) for k in keys(first)}, first)

def dot(a, b): return float((a * b).sum(dtype=torch.float64))     # summed in fp64: a plain fp32 sum over 12M values is off by ~0.3%
def norm(a): return dot(a, a) ** 0.5

# ---------------------------------------------------------------- task vectors
def extract_delta(base, target): return _map(lambda b, t: t - b, base, target)

def apply_delta(base, delta, scale=1.0): return _map(lambda b, d: b + scale * d, base, delta)

def recover_ft(base, blended, alpha):
    """Undo blended = lerp(base, ft, alpha). Rounding in `blended` comes back multiplied by 1 / alpha."""
    if not 0 < alpha: raise ValueError('alpha must be > 0: at 0 the blend holds nothing of the fine-tune')
    return _map(lambda b, m: b + (m - b) / alpha, base, blended)

# ---------------------------------------------------------------- merges
def lerp_merge(pre, ft, alpha): return _map(lambda a, b: torch.lerp(a, b, float(alpha)), pre, ft)

def slerp_tensor(w0, w1, alpha):
    """Rotate from w0's direction to w1's along the great circle; the norm goes linearly from |w0| to |w1|.
    So equal norms stay equal all the way (a lerp cuts the corner and shrinks). Falls back to a lerp where the
    angle is undefined or tiny: a zero tensor, dot > 0.9995, or opposite directions."""
    w0, w1, alpha = w0.float(), w1.float(), float(alpha)
    if alpha == 0.0: return w0.clone()
    if alpha == 1.0: return w1.clone()
    n0, n1 = norm(w0), norm(w1)
    if min(n0, n1) < EPS: return torch.lerp(w0, w1, alpha)
    c = dot(w0, w1) / (n0 * n1)
    if abs(c) > DOT_LINEAR: return torch.lerp(w0, w1, alpha)
    th = torch.acos(torch.tensor(c, dtype=torch.float64))
    s0, s1 = float(torch.sin((1 - alpha) * th) / torch.sin(th)), float(torch.sin(alpha * th) / torch.sin(th))
    n = (1 - alpha) * n0 + alpha * n1
    return w0 * (s0 * n / n0) + w1 * (s1 * n / n1)

def slerp_merge(pre, ft, alpha): return _map(lambda a, b: slerp_tensor(a, b, alpha), pre, ft)

def layerwise_merge(pre, ft, layer_alphas, text_alpha, cb0_alpha, cb_rest_alpha, mode='slerp', other_alpha=None):
    """A separate alpha for each transformer block and for three row ranges of the tied embedding.
    layer_alphas: one number for all blocks, or one per block. other_alpha: the final norm (default: the last block's)."""
    _check(pre, ft)
    mix = {'slerp': slerp_tensor, 'lerp': lambda a, b, x: torch.lerp(a.float(), b.float(), float(x))}[mode]
    L = n_blocks(pre)
    al = [float(layer_alphas)] * L if isinstance(layer_alphas, (int, float)) else [float(x) for x in layer_alphas]
    if len(al) != L: raise ValueError(f'{len(al)} layer alphas for {L} blocks')
    rest = al[-1] if other_alpha is None else other_alpha
    out = {}
    for k in keys(pre):
        if k == EMB:
            out[k] = torch.cat([mix(pre[k][sl], ft[k][sl], a) for sl, a in ((TEXT, text_alpha), (CB0, cb0_alpha), (CB_REST, cb_rest_alpha))])
        else:
            b = block_of(k); out[k] = mix(pre[k], ft[k], rest if b is None else al[b])
    return _retie(out, pre)

def trim_top_k(x, frac):
    """Keep exactly round(frac * n) entries of largest magnitude, zero the rest."""
    n = x.numel(); k = min(n, max(0, round(frac * n)))
    out = torch.zeros(n, dtype=x.dtype)
    if k:
        ix = torch.topk(x.abs().flatten(), k, sorted=False).indices
        out[ix] = x.flatten()[ix]
    return out.view_as(x)

def ties_dare_merge(base, deltas, weights, top_k_frac=0.2, dare_drop=0.0, seed=0):
    """base + the deltas after, tensor by tensor: DARE (drop entries at random, rescale the rest by 1 / (1 - p)), TIES trim
    (keep the top_k_frac largest entries), TIES sign vote (sign of the weighted sum; entries that disagree are dropped).
    weights are task-arithmetic scales, not averaging weights: one delta with weight 0.75 moves 0.75 of the way."""
    if len(deltas) != len(weights) or not deltas: raise ValueError('need one weight per delta')
    if not 0 < top_k_frac <= 1 or not 0 <= dare_drop < 1: raise ValueError('need 0 < top_k_frac <= 1 and 0 <= dare_drop < 1')
    _check(base, *deltas)
    g, out = torch.Generator().manual_seed(seed), {}
    for k in keys(base):
        parts = []
        for d, w in zip(deltas, weights):
            x = d[k].float()
            if dare_drop: x = x * (torch.rand(x.shape, generator=g) >= dare_drop) / (1 - dare_drop)
            parts.append(float(w) * trim_top_k(x, top_k_frac))
        vote = torch.sign(sum(parts))
        out[k] = base[k].float() + sum(torch.where(torch.sign(p) == vote, p, 0.0) for p in parts)
    return _retie(out, base)

def orthogonal_part(primary, aux):
    """The part of aux orthogonal to primary (whole tensor as one vector). Two passes: the second removes fp32 residue."""
    p, a = primary.float(), aux.float()
    pp = dot(p, p)
    if pp < EPS ** 2: return a.clone()
    for _ in range(2): a = a - (dot(p, a) / pp) * p
    return a

def orthogonal_task_arith(base, primary_delta, aux_delta, primary_scale=1.0, aux_scale=-0.5, project_out=True):
    """base + primary_scale * primary + aux_scale * aux, with aux first made orthogonal to primary in every tensor, so
    adding or subtracting it leaves the amount of `primary` in the model unchanged."""
    def one(b, p, a): return b + primary_scale * p + aux_scale * (orthogonal_part(p, a) if project_out else a)
    return _map(one, base, primary_delta, aux_delta)

# ---------------------------------------------------------------- diagnostics
SAMPLE = 10_000                                               # entries per tensor used for the sparsity profile (norms and cosines use all)

def _pieces(sd):
    # (labels, name, row slice): every weight once, the embedding cut into text / cb0 / cb1..cb7
    for k in keys(sd):
        if k == EMB:
            yield ['emb', 'emb.text'], k, TEXT
            for c in range(N_CB):
                lo = AUDIO_BASE + c * CB_SIZE
                yield ['emb', f'emb.cb{c}'] + (['emb.cb1-7'] if c else []), k, slice(lo, lo + CB_SIZE)
        else:
            b, s = block_of(k), sublayer_of(k)
            yield (['trunk', f'sub.{s}', f'block.{b}', f'block.{b}.{s}'] if b is not None else ['final_norm', f'sub.{s}']), k, slice(None)

def _profile(s, w):
    # s: sampled |delta| entries, w: how many real entries each stands for (tensors are sampled at different rates)
    s, ix = s.sort(descending=True); w = w[ix]
    e, c = (s.square() * w).cumsum(0, dtype=torch.float64), w.cumsum(0, dtype=torch.float64)
    top = {f'top{q}': float(e[torch.searchsorted(c, c[-1] * q / 100).clamp(max=len(e) - 1)] / e[-1].clamp(min=1e-30)) for q in (1, 10, 25)}
    return dict(top, near0=float(w[s < 0.1 * (e[-1] / c[-1]).sqrt()].sum() / c[-1]))

def checkpoint_diagnostics(base, ft, origin=None, profile=True):
    """How far ft is from base, for each block, sublayer and embedding slice:
      rel         |ft - base| / |base|
      cos         cosine between the two weight vectors;  norm_ratio  |ft| / |base|
      energy      this group's share of the squared delta of the whole model
      top1/10/25  share of the group's squared delta held by its largest 1 / 10 / 25% of entries (Gaussian: 8 / 44 / 72%)
      near0       share of entries below a tenth of the delta's rms (Gaussian: 8%);  zero: exactly unchanged
    profile=False skips top* and near0, the slow part.
    origin: also give delta_cos, the cosine between (base - origin) and (ft - origin), and both lengths relative to origin
    (rel_base, rel_ft), and rel_delta = |ft - base| / |base - origin|."""
    sds = [base, ft] + ([origin] if origin is not None else []); _check(*sds)
    acc, picks = {}, {}
    for labels, k, sl in _pieces(base):
        a, b = base[k][sl].float(), ft[k][sl].float(); d = b - a
        v = [dot(a, a), dot(b, b), dot(a, b), dot(d, d), float((d == 0).sum()), d.numel()]
        if origin is not None:
            o = origin[k][sl].float(); da, db = a - o, b - o
            v += [dot(da, da), dot(db, db), dot(da, db), dot(o, o)]
        v = torch.tensor(v, dtype=torch.float64)
        # an evenly spread sample; a stride coprime to the row length avoids reading the same columns every time
        flat = d.flatten(); stride = max(1, flat.numel() // SAMPLE)
        if stride > 1: stride |= 1; stride += 2 * (stride % 3 == 0)
        s = flat[::stride].abs(); w = torch.full_like(s, flat.numel() / s.numel())
        for lab in ['all'] + labels:
            acc[lab] = acc.get(lab, 0) + v; picks.setdefault(lab, []).append((s, w))
    total = float(acc['all'][3])
    out = {}
    for lab, v in acc.items():
        aa, bb, ab, dd, zero, n = v[:6].tolist()
        r = dict(rel=(dd / max(aa, EPS)) ** 0.5, cos=ab / max((aa * bb) ** 0.5, EPS), norm_ratio=(bb / max(aa, EPS)) ** 0.5,
                 energy=dd / max(total, EPS), zero=zero / n, n=int(n))
        if profile: r.update(_profile(*(torch.cat(t) for t in zip(*picks[lab]))))
        if origin is not None:
            da, db, dab, oo = v[6:].tolist()
            r.update(delta_cos=dab / max((da * db) ** 0.5, EPS), rel_base=(da / max(oo, EPS)) ** 0.5, rel_ft=(db / max(oo, EPS)) ** 0.5,
                     rel_delta=(dd / max(da, EPS)) ** 0.5)
        out[lab] = r
    return out

def format_diagnostics(diag, cols=None, detail=False):
    cols = cols or [c for c in ('rel', 'cos', 'norm_ratio', 'energy', 'top1', 'top10', 'top25', 'near0', 'delta_cos') if c in diag['all']]
    order = lambda l: (l != 'all', not l.startswith('block'), not l.startswith('sub'), [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', l)])
    rows = [l for l in sorted(diag, key=order) if detail or l.count('.') < 2]
    return '\n'.join([f"{'':16s}" + ''.join(f'{c:>11s}' for c in cols)] +
                     [f'{l:16s}' + ''.join(f'{diag[l][c]:11.4f}' for c in cols) for l in rows])

# ---------------------------------------------------------------- saving
def save_merged(base_ckpt, state_dict, out_path, meta):
    """The format tts.py loads: bf16 weights, the architecture cfg, cfg_scale, and the recipe under 'wsp'."""
    model = state_dict['model'] if 'model' in state_dict else state_dict
    _check(base_ckpt['model'], model)
    half = {k: model[k].to(torch.bfloat16).contiguous().clone() for k in keys(model)}
    bad = [k for k, v in half.items() if not torch.isfinite(v).all()]
    if bad: raise ValueError(f'non-finite weights: {bad[:4]}')
    ck = dict(model=_retie(half, model), cfg=dict(base_ckpt['cfg']), src=meta.get('src', 'wsp'), alpha=meta.get('alpha'),
              cfg_scale=meta.get('cfg_scale', 1.5), wsp=dict(meta))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(ck, out_path + '.part'); os.replace(out_path + '.part', out_path)
    return out_path
