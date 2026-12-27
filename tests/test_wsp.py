# python3 -m unittest tests/test_wsp.py     (CPU, seconds, no checkpoints or downloads: tiny models with the real layout)
import os, sys, math, tempfile, unittest
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'exp'))
import lab, wsp

L = 3
CFG = lab.get_cfg('big', n_layer=L, n_embd=16, n_head=2, block=64)

def tiny(seed):
    torch.manual_seed(seed)
    sd = {k: v.detach().clone() for k, v in lab.FlatLM(CFG).state_dict().items()}
    for k in sd:                                              # RMSNorm gains start at exactly 1: move them a little
        if sd[k].dim() == 1: sd[k] += 0.1 * torch.randn_like(sd[k])
    sd['head.weight'] = sd['wte.weight'].clone()              # two copies with equal values, as torch.load returns them
    return sd

def near(base, seed, size=0.3):
    # a "fine-tune": base plus a random delta of relative size `size`
    other, out = tiny(seed), {}
    for k in base: out[k] = base[k] + size * base[k].norm() / other[k].norm() * other[k]
    return out

def cos(a, b): return wsp.dot(a, b) / (wsp.norm(a) * wsp.norm(b))

class Base(unittest.TestCase):
    def setUp(s): s.pre = tiny(0); s.ft = near(s.pre, 1); s.other = near(s.pre, 2)
    def close(s, a, b, tol=1e-6): s.assertLessEqual(float((a.float() - b.float()).abs().max()), tol)
    def tied(s, sd):
        s.assertTrue(torch.equal(sd['wte.weight'], sd['head.weight'])); s.assertEqual(set(sd), set(s.pre))
        lab.FlatLM(CFG).load_state_dict(sd)

class TestSlerp(Base):
    def test_endpoints(s):
        for al, want in ((0, s.pre), (1, s.ft)):
            got = wsp.slerp_merge(s.pre, s.ft, al)
            for k in want: s.assertTrue(torch.equal(got[k], want[k]), k)
        a, b = s.pre['wte.weight'], s.ft['wte.weight']        # and no jump next to the endpoints
        s.close(wsp.slerp_tensor(a, b, 1e-6), a, 1e-5); s.close(wsp.slerp_tensor(a, b, 1 - 1e-6), b, 1e-5)
    def test_norm_preserved(s):
        g = torch.Generator().manual_seed(0)
        a, b = torch.randn(40, 30, generator=g), torch.randn(40, 30, generator=g); b *= a.norm() / b.norm()
        for al in (0.1, 0.25, 0.5, 0.6, 0.9):
            s.assertAlmostEqual(wsp.norm(wsp.slerp_tensor(a, b, al)) / wsp.norm(a), 1, places=5)
            s.assertLess(wsp.norm(torch.lerp(a, b, al)) / wsp.norm(a), 0.96)              # what slerp is there to avoid
        s.assertAlmostEqual(wsp.norm(wsp.slerp_tensor(a, 3 * b, 0.5)) / wsp.norm(a), 2, places=5)    # unequal: linear in alpha
    def test_constant_angle(s):
        a, b = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
        s.close(wsp.slerp_tensor(a, b, 1 / 3), torch.tensor([math.cos(math.pi / 6), math.sin(math.pi / 6)]))
    def test_linear_fallback(s):
        a = torch.randn(50, generator=torch.Generator().manual_seed(0))
        for x, y in ((a, a * 1.5), (a, a.clone()), (torch.zeros(50), a), (a, torch.zeros(50)), (a, -a), (torch.zeros(50),) * 2):
            got = wsp.slerp_tensor(x, y, 0.3); s.assertTrue(torch.isfinite(got).all()); s.close(got, torch.lerp(x, y, 0.3))

class TestLayerwise(Base):
    def test_slices_blocks_and_tie(s):
        al = [0.0, 0.5, 1.0]
        for mode, mix in (('lerp', torch.lerp), ('slerp', wsp.slerp_tensor)):
            m = wsp.layerwise_merge(s.pre, s.ft, al, 0.0, 1.0, 0.4, mode=mode); s.tied(m)
            w, p, f = m['wte.weight'], s.pre['wte.weight'], s.ft['wte.weight']
            s.assertEqual(w.shape, (128 + 8 * 2048, 16))
            s.assertTrue(torch.equal(w[:128], p[:128])); s.assertTrue(torch.equal(w[128:2176], f[128:2176]))
            s.close(w[2176:], mix(p[2176:], f[2176:], 0.4))
            for k in s.pre:
                b = wsp.block_of(k)
                if b is not None: s.close(m[k], mix(s.pre[k], s.ft[k], al[b]))
            s.close(m['trunk.nf.weight'], s.ft['trunk.nf.weight'])                       # default: follows the last block
    def test_uniform_equals_plain(s):
        m, u = wsp.layerwise_merge(s.pre, s.ft, 0.6, 0.6, 0.6, 0.6, mode='lerp'), wsp.lerp_merge(s.pre, s.ft, 0.6)
        for k in m: s.close(m[k], u[k])
    def test_bad_input(s):
        with s.assertRaises(ValueError): wsp.layerwise_merge(s.pre, s.ft, [0.5] * (L + 1), 0, 0, 0)
        s.ft['head.weight'][0] += 1
        with s.assertRaises(ValueError): wsp.slerp_merge(s.pre, s.ft, 0.5)
    def test_inputs_untouched(s):
        keep = {k: v.clone() for k, v in s.pre.items()}; d = wsp.extract_delta(s.pre, s.ft)
        wsp.layerwise_merge(s.pre, s.ft, 0.5, 0, 0, 1); wsp.ties_dare_merge(s.pre, [d], [1.0]); wsp.orthogonal_task_arith(s.pre, d, d)
        for k in keep: s.assertTrue(torch.equal(keep[k], s.pre[k]))

class TestTies(Base):
    def test_exact_fraction(s):
        d = wsp.extract_delta(s.pre, s.ft)
        for frac in (0.1, 0.25, 1.0):
            t = wsp.trim_top_k(d['wte.weight'], frac); n = t.numel()
            s.assertEqual(int((t != 0).sum()), round(frac * n))
            if frac < 1: s.assertGreaterEqual(float(t[t != 0].abs().min()), float(d['wte.weight'][t == 0].abs().max()))
        s.assertEqual(int((wsp.trim_top_k(torch.ones(100), 0.2) != 0).sum()), 20)        # equal magnitudes: still exact
        m = wsp.ties_dare_merge(s.pre, [d], [0.75], top_k_frac=0.25); s.tied(m)
        for k in d: s.close(m[k], s.pre[k] + 0.75 * wsp.trim_top_k(d[k], 0.25))
    def test_opposing_signs(s):
        base = {'w': torch.zeros(4)}
        a, b = {'w': torch.tensor([3.0, 1.0, 2.0, -1.0])}, {'w': torch.tensor([-1.0, 1.0, -2.0, -4.0])}
        s.close(wsp.ties_dare_merge(base, [a, b], [1, 1], 1.0)['w'], torch.tensor([3.0, 2.0, 0.0, -5.0]))   # loser dropped, a draw cancels
        s.close(wsp.ties_dare_merge(base, [a, b], [1, 4], 1.0)['w'], torch.tensor([-4.0, 5.0, -8.0, -17.0]))    # weights take part in the vote
    def test_dare(s):
        base, d = {'w': torch.zeros(20000)}, {'w': torch.ones(20000)}
        m = lambda seed: wsp.ties_dare_merge(base, [d], [1.0], 1.0, dare_drop=0.5, seed=seed)['w']
        s.assertEqual(set(m(0).unique().tolist()), {0.0, 2.0}); s.assertAlmostEqual(float(m(0).mean()), 1, delta=0.05)
        s.assertTrue(torch.equal(m(0), m(0))); s.assertFalse(torch.equal(m(0), m(1)))

class TestOrthogonal(Base):
    def test_orthogonal(s):
        p, q = wsp.extract_delta(s.pre, s.ft), wsp.extract_delta(s.pre, s.other)
        a = wsp.apply_delta(q, p, 0.5)                                                   # aux overlaps primary by construction
        for k in p:
            o = wsp.orthogonal_part(p[k], a[k])
            s.assertGreater(abs(cos(p[k], a[k])), 0.1); s.assertLess(abs(cos(p[k], o)), 1e-6)
        m = wsp.orthogonal_task_arith(s.pre, p, a, 0.8, -0.5); s.tied(m); got = wsp.extract_delta(s.pre, m)
        raw = wsp.extract_delta(s.pre, wsp.orthogonal_task_arith(s.pre, p, a, 0.8, -0.5, project_out=False))
        for k in p:
            amount = lambda d: wsp.dot(d[k], p[k]) / wsp.dot(p[k], p[k])
            s.assertAlmostEqual(amount(got), 0.8, places=4); s.assertGreater(abs(amount(raw) - 0.8), 0.05)
    def test_degenerate(s):
        a = torch.randn(10); s.assertTrue(torch.equal(wsp.orthogonal_part(torch.zeros(10), a), a))
        s.assertLess(wsp.norm(wsp.orthogonal_part(a, 3 * a)), 1e-5)

class TestDeltaAndSave(Base):
    def test_recover_inverts_lerp(s):
        for al in (0.3, 0.6, 0.7, 1.0):
            r = wsp.recover_ft(s.pre, wsp.lerp_merge(s.pre, s.ft, al), al)
            for k in r: s.close(r[k], s.ft[k], 4 * 1.2e-7 * float(s.ft[k].abs().max()) / al)      # a few fp32 ulps, over alpha
        with s.assertRaises(ValueError): wsp.recover_ft(s.pre, s.ft, 0)
    def test_delta_roundtrip(s):
        r = wsp.apply_delta(s.pre, wsp.extract_delta(s.pre, s.ft))
        for k in r: s.close(r[k], s.ft[k], 1e-6)
    def test_diagnostics(s):
        only = {k: v.clone() for k, v in s.pre.items()}
        only['trunk.blocks.1.attn.qkv.weight'] *= 1.1; only['wte.weight'][128:2176] *= 1.2; only['head.weight'] = only['wte.weight']
        d = wsp.checkpoint_diagnostics(s.pre, only)
        s.assertAlmostEqual(d['emb.cb0']['rel'], 0.2, places=4); s.assertEqual(d['emb.text']['rel'], 0); s.assertEqual(d['block.0']['rel'], 0)
        s.assertGreater(d['block.1.attn']['rel'], 0.05); s.assertEqual(d['block.1.mlp']['zero'], 1)
        s.assertAlmostEqual(d['all']['energy'], 1); s.assertAlmostEqual(d['emb']['energy'] + d['trunk']['energy'] + d['final_norm']['energy'], 1)
        s.assertEqual(d['all']['n'], sum(v.numel() for k, v in s.pre.items() if k != 'head.weight'))        # tied weight counted once
        s.assertAlmostEqual(wsp.checkpoint_diagnostics(s.ft, s.ft, origin=s.pre)['all']['delta_cos'], 1, places=6)
        wsp.format_diagnostics(d, detail=True)
    def test_save(s):
        with tempfile.TemporaryDirectory() as t:
            p = wsp.save_merged(dict(model=s.pre, cfg=CFG), wsp.slerp_merge(s.pre, s.ft, 0.6), f'{t}/x.pt', dict(recipe='slerp_0.6', cfg_scale=1.5))
            ck = torch.load(p, weights_only=False)
        s.assertEqual((ck['cfg'], ck['cfg_scale'], ck['wsp']['recipe']), (CFG, 1.5, 'slerp_0.6'))
        s.assertTrue(all(v.dtype == torch.bfloat16 for v in ck['model'].values())); s.tied(ck['model'])

if __name__ == '__main__': unittest.main()
