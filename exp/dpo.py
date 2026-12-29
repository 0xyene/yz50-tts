"""Preference tuning for v3 on (chosen, rejected) takes from exp/make_pairs.py: anchored DPO, as in Spero-1 (a frozen
reference model, a small SFT term on the chosen take so the voice does not drift). Log-probs use the same per-codebook
softmax as sampling. Saves v3-format checkpoints that tts.py loads.

python exp/dpo.py --ckpt v3.pt --pairs pairs.npy --out dpo/ [--steps 200 --beta 0.1 --lr 2e-6 --save 50,100,200]
"""
import os, sys, json, argparse, time, copy, random
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from lab import FlatLM, BOS, SEP, EOS, ME, AUDIO_BASE, CB_SIZE, encode_text

def seq(text, codes):
    K = codes.shape[1]
    a = (codes.astype(np.int64) + AUDIO_BASE + np.arange(K) * CB_SIZE).reshape(-1)
    head = [BOS, ME] + encode_text(text) + [SEP]
    return np.concatenate([head, a, [EOS]]), len(head)

def logp(model, seqs, dev):
    # summed log-prob of every audio token and EOS, softmax over the codebook that comes next (+EOS on codebook 0)
    L = max(len(s) for s, _ in seqs) - 1
    x = torch.zeros(len(seqs), L, dtype=torch.long); y = torch.full((len(seqs), L), -100, dtype=torch.long)
    for i, (s, h) in enumerate(seqs):
        t = torch.tensor(s); n = len(s) - 1
        x[i, :n] = t[:-1]; y[i, h - 1:n] = t[h:]
    x, y = x.to(dev), y.to(dev)
    hdn = model.hidden(x); valid = y >= 0
    hv, yv = hdn[valid], y[valid]
    cv = torch.where(yv == EOS, 0, (yv - AUDIO_BASE).clamp(min=0) // CB_SIZE).clamp(max=model.K - 1)
    full = model.head(hv).float()
    lo = AUDIO_BASE + cv * CB_SIZE
    logits = torch.cat([full.gather(1, lo.unsqueeze(1) + torch.arange(CB_SIZE, device=dev)),
                        torch.where(cv == 0, full[:, EOS], torch.full_like(full[:, EOS], -1e4)).unsqueeze(1)], 1)
    tgt = torch.where(yv == EOS, CB_SIZE, yv - lo)
    lp = -F.cross_entropy(logits, tgt, reduction='none')
    row = valid.nonzero()[:, 0]
    tot = torch.zeros(len(seqs), device=dev).index_add_(0, row, lp)
    cnt = torch.zeros(len(seqs), device=dev).index_add_(0, row, torch.ones_like(lp))
    return tot, cnt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--pairs', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=200); ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--beta', type=float, default=0.1); ap.add_argument('--lr', type=float, default=2e-6)
    ap.add_argument('--sft', type=float, default=0.1, help='weight of the per-token NLL on chosen takes (the anchor)')
    ap.add_argument('--save', default='50,100,200'); ap.add_argument('--name', default='dpo')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(); dev = a.device; os.makedirs(a.out, exist_ok=True); torch.manual_seed(0); random.seed(0)
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'], dropout=0.0)
    pol = FlatLM(cfg).to(dev); pol.load_state_dict({k: v.float() for k, v in ck['model'].items()})
    ref = copy.deepcopy(pol).eval()
    for p in ref.parameters(): p.requires_grad_(False)
    pairs = list(np.load(a.pairs, allow_pickle=True))
    data = [(seq(p['text'], p['chosen']), seq(p['text'], p['rejected'])) for p in pairs]
    print(len(data), 'pairs', flush=True)
    opt = torch.optim.AdamW([p for p in pol.parameters() if p.requires_grad], lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    amp = torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=dev == 'cuda')
    saves, hist, t0 = {int(s) for s in a.save.split(',')}, [], time.time()
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / 10)
        for gr in opt.param_groups: gr['lr'] = lr
        b = random.sample(data, min(a.batch, len(data)))
        seqs = [c for c, _ in b] + [r for _, r in b]; n = len(b)
        with amp:
            pl, cnt = logp(pol, seqs, dev)
            with torch.no_grad(): rl, _ = logp(ref, seqs, dev)
        margin = (pl[:n] - rl[:n]) - (pl[n:] - rl[n:])
        dpo = -F.logsigmoid(a.beta * margin).mean()
        sft = -(pl[:n] / cnt[:n]).mean()
        loss = dpo + a.sft * sft
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        acc = (margin > 0).float().mean().item()
        hist.append(dict(step=step, dpo=dpo.item(), sft=sft.item(), margin=margin.mean().item(), acc=acc))
        if step % 10 == 0:
            m = {k: np.mean([h[k] for h in hist[-10:]]) for k in ('dpo', 'sft', 'margin', 'acc')}
            print(f"[{a.name}] step {step} dpo {m['dpo']:.3f} sft {m['sft']:.3f} margin {m['margin']:.2f} acc {m['acc']:.2f} | {time.time() - t0:.0f}s", flush=True)
        if step in saves:
            torch.save(dict(model={k: v.to(torch.bfloat16) for k, v in pol.state_dict().items()}, cfg=ck['cfg'],
                            cfg_scale=ck.get('cfg_scale', 1.5), step=step, dpo=vars(a)), f'{a.out}/{a.name}_step{step:04d}.pt')
    json.dump(hist, open(f'{a.out}/{a.name}_hist.json', 'w'))

if __name__ == '__main__':
    main()
