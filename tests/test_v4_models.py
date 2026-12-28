"""CPU smoke tests for exp/v4_models.py:  python3 -m unittest tests/test_v4_models.py

Small presets run real forward / backward / Muon+AdamW steps / sampling on tiny batches; large presets are built on the
meta device (no memory) to check their parameter counts. The opt-in upgrades (Canon, mHC, CTC, NorMuon) run on `tiny`
models whose zero-initialised parts are filled with noise first, because a fresh model would hide mistakes in them.
"""
import contextlib
import copy
import io
import json
import math
import os
import re
import shlex
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'exp'))
import bench  # noqa: E402
import lab_v4_codec as L4  # noqa: E402
import v4_models as V  # noqa: E402

warnings.filterwarnings('ignore', category=UserWarning)
KINDS = list(V.MODELS)
RANGES = {'small': (35e6, 45e6), 'large': (250e6, 300e6)}


def frontier(kind):
    """Every upgrade the model supports."""
    return dict(canon=True, mhc_lanes=4, **({} if kind == 'dual_ar_mimi16' else dict(ctc_weight=0.1)))


def read(path):
    with open(os.path.join(ROOT, path), encoding='utf-8') as f:
        return f.read()


def tiny(kind, noise=0.0, seed=0, **over):
    torch.manual_seed(seed)
    m = V.build_model(kind, 'tiny', n_layers=3, **over)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(noise * torch.randn_like(p))
    return m


def toy_batch(B=4, L=20, T=37, n_frames=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    text_len = torch.tensor([20, 15, 9, 12][:B])
    text_mask = V.lengths_to_mask(text_len, L)
    text = torch.randint(16, 73, (B, L), generator=g) * text_mask
    speaker = torch.tensor([4, 5, 6, 4][:B])
    mel_mask = V.lengths_to_mask(torch.tensor([37, 30, 21, 25][:B]), T)
    mel = torch.randn(B, T, V.N_MELS, generator=g) * mel_mask[..., None]
    code_mask = V.lengths_to_mask(torch.tensor([12, 9, 5, 7][:B]), n_frames)
    codes = torch.randint(0, V.MIMI_CODES, (B, n_frames, V.MIMI_CB), generator=g) * code_mask[..., None]
    return dict(text=text, text_mask=text_mask, speaker=speaker, mel=mel, mel_mask=mel_mask, codes=codes, code_mask=code_mask)


def run_loss(model, b, generator=None):
    if isinstance(model, V.DualARMimi16):
        return model(b['text'], b['text_mask'], b['codes'], b['code_mask'], b['speaker'], generator=generator)
    return model(b['text'], b['text_mask'], b['mel'], b['mel_mask'], b['speaker'], generator=generator)


class TestParamCounts(unittest.TestCase):
    def test_presets_in_range(self):
        for kind in KINDS:
            for preset, (lo, hi) in RANGES.items():
                with torch.device('meta'):
                    n = V.count_params(V.build_model(kind, preset))
                with self.subTest(kind=kind, preset=preset, params=n):
                    self.assertTrue(lo <= n <= hi, f'{kind}/{preset}: {n / 1e6:.1f}M not in {lo / 1e6:.0f}-{hi / 1e6:.0f}M')


class TestMuonSplit(unittest.TestCase):
    def test_partition(self):
        for kind in KINDS:
            with torch.device('meta'):
                m = V.build_model(kind, 'small')
            muon, adamw = V.get_muon_param_groups(m, lr=1e-3, muon_lr=0.02, wd=0.1)
            mu = muon[0]['params']
            ad = [p for g in adamw for p in g['params']]
            with self.subTest(kind=kind):
                ids = [id(p) for p in mu + ad]
                self.assertEqual(len(ids), len(set(ids)), 'a parameter is in two groups')
                self.assertEqual(set(ids), {id(p) for p in m.parameters()}, 'a parameter is in no group')
                self.assertTrue(all(p.dim() == 2 for p in mu), 'Muon got a non-2D tensor')
                hidden = {id(mod.weight) for mod in m.modules() if isinstance(mod, V.HiddenLinear)}
                self.assertEqual({id(p) for p in mu}, hidden)
                # nothing that is an embedding, head, conv, norm or AdaLN modulation reaches Muon
                for name, mod in m.named_modules():
                    if isinstance(mod, (nn.Embedding, nn.Conv1d, nn.RMSNorm)) or (
                            isinstance(mod, nn.Linear) and not isinstance(mod, V.HiddenLinear)):
                        for p in mod.parameters(recurse=False):
                            self.assertNotIn(id(p), {id(q) for q in mu}, name)
                no_decay = adamw[1]['params']
                self.assertTrue(all(p.dim() < 2 or p.shape[0] == 1 for p in no_decay))

    def test_partition_frontier(self):
        for kind in KINDS:
            with torch.device('meta'):
                m, base = V.build_model(kind, 'small', **frontier(kind)), V.build_model(kind, 'small')
            muon, (decay, no_decay) = V.get_muon_param_groups(m)
            mu, de, nd = ({id(p) for p in g['params']} for g in (muon[0], decay, no_decay))
            with self.subTest(kind=kind):
                self.assertEqual(len(mu) + len(de) + len(nd), len(list(m.parameters())))
                self.assertEqual(mu | de | nd, {id(p) for p in m.parameters()})
                self.assertEqual(mu, {id(x.weight) for x in m.modules() if isinstance(x, V.HiddenLinear)})
                self.assertEqual(len(mu), len(V.get_muon_param_groups(base)[0][0]['params']))   # no upgrade adds a Muon matrix
                mixes = [x for x in m.modules() if isinstance(x, V.LaneMix)]
                self.assertEqual(len(mixes), m.c.n_layers)                                       # main trunk only
                self.assertTrue({id(p) for x in mixes for p in x.parameters()} <= nd)
                self.assertTrue({id(x.conv.weight) for x in m.modules() if isinstance(x, V.Canon1d)} <= de)


class TestTraining(unittest.TestCase):
    def test_forward_backward_optimizer(self):
        b = toy_batch()
        for kind in KINDS:
            with self.subTest(kind=kind):
                torch.manual_seed(0)
                m = V.build_model(kind, 'small', cond_drop=0.5)       # every CFG null path is exercised
                opts = V.build_optimizers(m, lr=1e-3, muon_lr=0.02, wd=0.1)
                self.assertIsInstance(opts[1], V.Muon)
                g = torch.Generator().manual_seed(1)
                got, losses = set(), []
                for _ in range(4):        # AdaLN-Zero: only the final layers see gradient before the first step
                    out = run_loss(m, b, g)
                    self.assertTrue(torch.isfinite(out['loss']), f'{kind}: loss {out["loss"]}')
                    for o in opts:
                        o.zero_grad(set_to_none=True)
                    out['loss'].backward()
                    for n, p in m.named_parameters():
                        if p.grad is not None:
                            self.assertTrue(torch.isfinite(p.grad).all(), f'{kind}: non-finite grad in {n}')
                            if p.grad.abs().sum() > 0:
                                got.add(n)
                    for o in opts:
                        o.step()
                    losses.append(out['loss'].item())
                    self.assertTrue(all(torch.isfinite(p).all() for p in m.parameters()), f'{kind}: NaN weights')
                missing = [n for n, _ in m.named_parameters() if n not in got]
                self.assertEqual(missing, [], f'{kind}: parameters never received a gradient')
                self.assertLess(losses[-1], losses[0], f'{kind}: loss did not go down {losses}')

    def test_flow_path_and_grid(self):
        fm = V.FlowMatching(sigma_min=0.0)
        x1, x0 = torch.randn(3, 5), torch.randn(3, 5)
        xt, u = fm.path(x1, torch.tensor([0.0, 0.5, 1.0]), x0)
        self.assertTrue(torch.allclose(xt[0], x0[0]) and torch.allclose(xt[2], x1[2]))
        self.assertTrue(torch.allclose(u, x1 - x0))
        grid = fm.time_grid(16, sway=-1.0)
        self.assertAlmostEqual(float(grid[0]), 0.0)
        self.assertAlmostEqual(float(grid[-1]), 1.0, places=5)
        self.assertTrue((grid[1:] > grid[:-1]).all())
        self.assertLess(float(grid[1]), 1 / 16)                       # sway < 0: finer steps near noise
        # the exact OT velocity integrates to x1 with either solver
        for solver in ('euler', 'midpoint'):
            x = fm.solve(lambda x, t, guided: (x1 - x0, None), x0, 8, solver, sway=-1.0)
            self.assertTrue(torch.allclose(x, x1, atol=1e-5), solver)


class TestDecodingMatchesTraining(unittest.TestCase):
    """KV-cached incremental decoding must reproduce the teacher-forced (training) computation."""

    def test_ar_flow_backbone_cache(self):
        torch.manual_seed(0)
        m = V.build_model('ar_flow', 'tiny').eval()
        b = toy_batch(B=2)
        H, Hm = m.text_enc(b['text'], b['text_mask'])
        X, _ = m.patchify(b['mel'], b['mel_mask'])
        with torch.no_grad():
            full = m.backbone_states(m.embed_inputs(X[:, :-1], bos=True), H, Hm, b['speaker'])
            caches = m.backbone.new_caches()
            steps = [m.backbone_states(m.embed_inputs(X[:, :0], bos=True), H, Hm, b['speaker'], caches, 0)]
            for t in range(X.shape[1] - 1):
                steps.append(m.backbone_states(m.embed_inputs(X[:, t:t + 1]), H, Hm, b['speaker'], caches, t + 1))
        self.assertTrue(torch.allclose(full, torch.cat(steps, 1), atol=1e-5))

    def test_dual_ar_trunk_and_depth_cache(self):
        torch.manual_seed(0)
        m = V.build_model('dual_ar_mimi16', 'tiny').eval()
        b = toy_batch(B=2)
        H, Hm = m.text_enc(b['text'], b['text_mask'])
        codes = b['codes']
        bos = torch.full((2, 1, V.MIMI_CB), m.BOS)
        with torch.no_grad():
            frames = torch.cat([bos, codes], 1)
            full = m.trunk_states(frames, H, Hm, b['speaker'])
            caches = m.trunk.new_caches()
            inc = [m.trunk_states(frames[:, :3], H, Hm, b['speaker'], caches, 0)]
            for t in range(3, frames.shape[1]):
                inc.append(m.trunk_states(frames[:, t:t + 1], H, Hm, b['speaker'], caches, t))
            self.assertTrue(torch.allclose(full, torch.cat(inc, 1), atol=1e-5))
            # depth: teacher-forced logits == incremental logits when picking the teacher codes
            h, nxt = full[:, 0], codes[:, 0]
            ref = m.depth_logits(h, nxt)
            seen = []
            m.depth_decode(h, lambda k, lg: (seen.append(lg), nxt[:, k])[1])
            for k in range(V.MIMI_CB):
                self.assertTrue(torch.allclose(ref[k], seen[k], atol=1e-5), f'codebook {k}')


class TestSampling(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.b = toy_batch(B=2)
        self.g = torch.Generator().manual_seed(0)

    def test_ar_flow_generate_cfg_prompt(self):
        b, P = self.b, V.MEL_PATCH
        m = V.build_model('ar_flow', 'small').eval()
        m.stop.bias.data.fill_(-20.0)                                 # never stop: exact lengths
        prompt = torch.randn(1, 4 * P, V.N_MELS)
        for kw in (dict(prompt_mel=prompt, cfg_scale=2.0, solver='midpoint'),
                   dict(prompt_mel=None, cfg_scale=1.0, solver='euler')):
            out = m.generate(b['text'], b['text_mask'], b['speaker'], max_patches=5, n_steps=4, generator=self.g, **kw)
            self.assertEqual([tuple(o.shape) for o in out], [(5 * P, V.N_MELS)] * 2)
            self.assertTrue(all(torch.isfinite(o).all() for o in out))
        m.stop.bias.data.fill_(20.0)                                  # always stop: min_patches
        out = m.generate(b['text'], b['text_mask'], b['speaker'], max_patches=5, n_steps=2, min_patches=2, generator=self.g)
        self.assertEqual([o.shape[0] for o in out], [2 * P, 2 * P])

    def test_mmdit_generate_cfg_prompt(self):
        b = self.b
        m = V.build_model('mmdit_flow', 'small').eval()
        prompt = torch.randn(1, 30, V.N_MELS)
        out = m.generate(b['text'], b['text_mask'], b['speaker'], prompt_mel=prompt, total_frames=torch.tensor([80, 60]),
                         n_steps=4, cfg_scale=2.0, generator=self.g)
        self.assertEqual([tuple(o.shape) for o in out], [(50, V.N_MELS), (30, V.N_MELS)])
        self.assertTrue(all(torch.isfinite(o).all() for o in out))
        out = m.generate(b['text'], b['text_mask'], b['speaker'], n_steps=2, cfg_scale=2.0, generator=self.g)
        self.assertTrue(all(o.shape[0] >= 8 for o in out))           # duration predictor path

    def test_dual_ar_generate_cfg_prompt(self):
        b = self.b
        m = V.build_model('dual_ar_mimi16', 'small').eval()
        prompt = torch.randint(0, V.MIMI_CODES, (1, 5, V.MIMI_CB))
        out = m.generate(b['text'], b['text_mask'], b['speaker'], prompt_codes=prompt, max_frames=6, cfg_scale=2.0,
                         generator=self.g)
        self.assertEqual(len(out), 2)
        for o in out:
            self.assertEqual(o.shape[1], V.MIMI_CB)
            self.assertTrue(0 < o.shape[0] <= 6 and int(o.min()) >= 0 and int(o.max()) < V.MIMI_CODES)


class TestNorMuon(unittest.TestCase):
    def test_update_matches_formula(self):
        torch.manual_seed(0)
        for shape in ((8, 20), (20, 8)):
            p = nn.Parameter(torch.randn(shape)); ref = p.detach().clone()
            opt = V.NorMuon([p], lr=0.1, momentum=0.9, weight_decay=0.2)
            buf, v = torch.zeros(shape), torch.zeros(shape[0], 1)
            for t in range(1, 4):
                g = torch.randn(shape) * torch.logspace(-2, 0, shape[0])[:, None]             # rows of very different size
                p.grad = g.clone(); opt.step()
                buf = 0.9 * buf + g
                u = V.newton_schulz(g + 0.9 * buf)
                v = 0.95 * v + 0.05 * u.pow(2).mean(1, keepdim=True)
                w = u / ((v / (1 - 0.95 ** t)).sqrt() + 1e-8)
                w = w * u.norm() / w.norm()
                self.assertAlmostEqual(float(w.norm() / u.norm()), 1.0, places=5)              # same step length as Muon
                ref = ref * (1 - 0.1 * 0.2) - 0.1 * max(1.0, shape[0] / shape[1]) ** 0.5 * w
                self.assertTrue(torch.allclose(p, ref, atol=1e-6), f'{shape} step {t}')
        self.assertEqual(opt.state[p]['v_row'].shape, (20, 1))

    def test_zero_grad_and_state_dict(self):
        p = nn.Parameter(torch.ones(4, 6)); opt = V.NorMuon([p], lr=0.1)
        p.grad = torch.zeros(4, 6); opt.step()
        self.assertTrue(torch.equal(p, torch.ones(4, 6)))
        g = torch.randn(4, 6); p.grad = g; opt.step()
        q = nn.Parameter(p.detach().clone()); opt2 = V.NorMuon([q], lr=0.1); opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
        p.grad = g.clone(); q.grad = g.clone(); opt.step(); opt2.step()
        self.assertTrue(torch.equal(p, q))

    def test_build_optimizers(self):
        m = tiny('ar_flow')
        self.assertIs(type(V.build_optimizers(m)[1]), V.Muon)
        self.assertIs(type(V.build_optimizers(m, opt='normuon')[1]), V.NorMuon)
        with self.assertRaises(KeyError):
            V.build_optimizers(m, opt='sgd')


class TestFrontier(unittest.TestCase):
    def test_defaults_change_nothing(self):
        for kind in KINDS:
            c = V.get_config(kind, 'small')
            self.assertEqual((c.canon, c.mhc_lanes, c.ctc_weight, c.input_noise), (False, 1, 0.0, 0.0))
            old = {k: v for k, v in V.config_to_dict(c).items() if k not in ('canon', 'mhc_lanes', 'ctc_weight')}
            self.assertEqual(V.config_from_dict(old), c)                      # a config saved before the upgrades
            with torch.device('meta'):
                names = [n for n, _ in V.build_model(kind, 'small').named_parameters()]
            self.assertFalse([n for n in names if any(x in n for x in ('canon', 'lanes', 'ctc'))])

    def test_param_counts_small(self):
        for kind in KINDS:
            with torch.device('meta'):
                base, front = (V.count_params(V.build_model(kind, 'small', **kw)) for kw in ({}, frontier(kind)))
            with self.subTest(kind=kind, base=base, frontier=front):
                self.assertTrue(base < front < base + 0.3e6)

    def test_fresh_canon_and_mhc_are_the_identity(self):
        # base weights (made non-trivial) copied into a model with Canon + mHC: the same loss
        b = toy_batch()
        for kind in KINDS:
            base = tiny(kind, noise=0.05).eval()
            up = tiny(kind, seed=1, canon=True, mhc_lanes=4).eval()
            miss, extra = up.load_state_dict(base.state_dict(), strict=False)
            self.assertEqual(extra, [])
            self.assertTrue(miss and all('canon_' in n or '.lanes.' in n for n in miss))
            with torch.no_grad():
                a, c = (float(run_loss(m, b, torch.Generator().manual_seed(3))['loss']) for m in (base, up))
            self.assertAlmostEqual(a, c, places=4, msg=kind)

    def test_training_reaches_every_parameter(self):
        b = toy_batch()
        b['mel'], b['mel_mask'] = torch.randn(4, 160, V.N_MELS), V.lengths_to_mask(torch.tensor([160, 130, 90, 100]), 160)
        for kind in KINDS:
            with self.subTest(kind=kind):
                m = tiny(kind, cond_drop=0.5, **frontier(kind))
                opts = V.build_optimizers(m, lr=1e-3, muon_lr=0.02, wd=0.1, opt='normuon')
                g, got, losses = torch.Generator().manual_seed(1), set(), []
                for _ in range(8):
                    out = run_loss(m, b, g)
                    self.assertTrue(torch.isfinite(out['loss']))
                    self.assertEqual('ctc' in out, kind != 'dual_ar_mimi16')
                    for o in opts:
                        o.zero_grad(set_to_none=True)
                    out['loss'].backward()
                    for n, p in m.named_parameters():
                        if p.grad is not None:
                            self.assertTrue(torch.isfinite(p.grad).all(), n)
                            if p.grad.abs().max() > 1e-9:
                                got.add(n)
                    for o in opts:
                        o.step()
                    losses.append(out['loss'].item())
                self.assertLess(losses[-1], losses[0], losses)
                missing = {n.split('.', 1)[1] for n, _ in m.named_parameters() if n not in got}
                self.assertLessEqual(missing, {'lanes.0.M_res', 'lanes.0.h_pre', 'lanes.2.M_res'})   # see LaneMix
                mix = next(x for x in m.modules() if isinstance(x, V.Stack) and x.lanes is not None).lanes[1]
                self.assertGreater(float(mix.h_post.detach().std()), 0, 'the lanes stayed copies of each other')
                H = V.sinkhorn_knopp(mix.M_res.detach())
                self.assertTrue(torch.allclose(H.sum(0), torch.ones(4)) and torch.allclose(H.sum(1), torch.ones(4)))


class TestCanon(unittest.TestCase):
    def test_layer(self):
        torch.manual_seed(0)
        x = torch.randn(2, 9, 6)
        for causal, kernel in ((True, 4), (False, 5)):
            c = V.Canon1d(6, 4, causal)
            self.assertEqual(c.conv.weight.shape, (6, 1, kernel))
            self.assertTrue(torch.equal(c(x), x))                             # zero init = identity
            nn.init.normal_(c.conv.weight)
            y = x.clone(); y[:, 4] += 1.0
            moved = [t for t in range(9) if not torch.allclose(c(x)[:, t], c(y)[:, t])]
            self.assertEqual(moved, [4, 5, 6, 7] if causal else [2, 3, 4, 5, 6])

    def test_padding_does_not_leak(self):
        m = tiny('mmdit_flow', noise=0.05, canon=True).eval()
        b = toy_batch(B=2)
        junk = torch.where(b['text_mask'], b['text'], torch.full_like(b['text'], 40))
        with torch.no_grad():
            (h1, _), (h2, _) = m.text_enc(b['text'], b['text_mask']), m.text_enc(junk, b['text_mask'])
        self.assertTrue(torch.allclose(h1, h2, atol=1e-6))


class TestLanes(unittest.TestCase):
    def test_sinkhorn(self):
        torch.manual_seed(0)
        for std in (0.0, 0.1, 1.0, 3.0):                                      # far from the start too, where 10 rounds alone are not enough
            for start in (0.0, 4.0):
                H = V.sinkhorn_knopp(start * torch.eye(4) + std * torch.randn(4, 4), iters=10)
                self.assertGreaterEqual(float(H.min()), 0.0)
                self.assertTrue(torch.allclose(H.sum(0), torch.ones(4), atol=1e-5))
                self.assertTrue(torch.allclose(H.sum(1), torch.ones(4), atol=1e-5))
        self.assertGreater(float(V.sinkhorn_knopp(4.0 * torch.eye(4)).diagonal().min()), 0.9)       # starts near the identity

    def test_grad_flow(self):
        mix = V.LaneMix(4, 1)
        lanes = torch.randn(2, 5, 4, 8)
        (mix.write(lanes, mix.read(lanes)) * torch.randn(2, 5, 4, 8)).sum().backward()
        for n, p in mix.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 1e-3, n)


class TestFrontierDecoding(unittest.TestCase):
    """Step-by-step decoding with Canon and lane caches against the full training pass."""
    SETTINGS = (dict(canon=True), dict(mhc_lanes=4), dict(canon=True, mhc_lanes=4))

    def check(self, full, steps, msg):
        self.assertLess(float((full - torch.cat(steps, 1)).abs().max()), 1e-4, msg)

    @torch.no_grad()
    def test_ar_flow(self):
        b = toy_batch(B=2, T=61)
        b['mel'] = torch.randn(2, 61, V.N_MELS); b['mel_mask'] = torch.ones(2, 61, dtype=torch.bool)
        for kw in self.SETTINGS:
            m = tiny('ar_flow', noise=0.1, **kw).eval()
            H, Hm = m.text_enc(b['text'], b['text_mask'])
            X, _ = m.patchify(b['mel'], b['mel_mask'])
            state = lambda x, caches, pos: m.backbone_states(x, H, Hm, b['speaker'], caches, pos)
            full = state(m.embed_inputs(X, bos=True), None, 0)
            for first in (0, 1, 5):                                           # prompt patches in the first cached pass
                caches = m.backbone.new_caches()
                steps = [state(m.embed_inputs(X[:, :first], bos=True), caches, 0)]
                steps += [state(m.embed_inputs(X[:, t:t + 1]), caches, t + 1) for t in range(first, X.shape[1])]
                self.check(full, steps, f'{kw} first {first}')
            if m.c.canon:
                self.assertEqual(caches[0]['canon_a'].shape, (2, 3, m.c.dim))
                self.assertEqual(caches[0]['canon_m'].shape, (2, 3, m.c.dim))

    @torch.no_grad()
    def test_dual_ar(self):
        b = toy_batch(B=2)
        for kw in self.SETTINGS:
            m = tiny('dual_ar_mimi16', noise=0.1, **kw).eval()
            H, Hm = m.text_enc(b['text'], b['text_mask'])
            frames = torch.cat([torch.full((2, 1, V.MIMI_CB), m.BOS), b['codes']], 1)
            state = lambda f, caches, pos: m.trunk_states(f, H, Hm, b['speaker'], caches, pos)
            full, caches = state(frames, None, 0), m.trunk.new_caches()
            steps = [state(frames[:, :2], caches, 0)] + [state(frames[:, t:t + 1], caches, t) for t in range(2, frames.shape[1])]
            self.check(full, steps, f'trunk {kw}')
            h, nxt, seen = full[:, 0], b['codes'][:, 0], []
            ref = m.depth_logits(h, nxt)
            m.depth_decode(h, lambda k, lg: (seen.append(lg), nxt[:, k])[1])
            for k in range(V.MIMI_CB):
                self.assertLess(float((ref[k] - seen[k]).abs().max()), 1e-4, f'depth {kw} codebook {k}')

    def test_generate(self):
        b = toy_batch(B=2)
        g = torch.Generator().manual_seed(0)
        for kind in KINDS:
            m = tiny(kind, noise=0.05, **frontier(kind)).eval()
            kw = dict(ar_flow=dict(max_patches=4, n_steps=2, prompt_mel=torch.randn(1, 8, V.N_MELS)),
                      mmdit_flow=dict(n_steps=2, prompt_mel=torch.randn(1, 8, V.N_MELS)),
                      dual_ar_mimi16=dict(max_frames=4))[kind]
            for o in m.generate(b['text'], b['text_mask'], b['speaker'], generator=g, **kw):
                self.assertTrue(torch.isfinite(o.float()).all(), kind)


class TestPrompt(unittest.TestCase):
    """MMDiTFlowTTS: the keep channel and prompt-consistency inference."""

    def setUp(self):
        self.b, self.m, self.Tp = toy_batch(B=2), tiny('mmdit_flow', noise=0.05).eval(), 12
        self.prompt = torch.randn(1, self.Tp, V.N_MELS)

    def record(self, **kw):
        """generate() with every velocity call written down: [(x_t, cond_mel, keep, t)], x0, output."""
        calls, real = [], self.m.velocity
        def spy(x, cond, keep, t, *rest):
            calls.append((x.clone(), cond, keep, float(t[0])))
            return real(x, cond, keep, t, *rest)
        kw = dict(dict(prompt_mel=self.prompt, total_frames=torch.tensor([40, 33]), n_steps=5, cfg_scale=2.0), **kw)
        with mock.patch.object(self.m, 'velocity', spy):
            out = self.m.generate(self.b['text'], self.b['text_mask'], self.b['speaker'],
                                  generator=torch.Generator().manual_seed(7), **kw)
        return calls, torch.randn(2, 40, V.N_MELS, generator=torch.Generator().manual_seed(7)), out

    def test_keep_channel_separates_hidden_from_average(self):
        b, m = self.b, self.m
        H, Hm = m.text_enc(b['text'], b['text_mask'])
        x, zero = torch.randn_like(b['mel']), torch.zeros_like(b['mel'])
        on = torch.zeros_like(b['mel_mask']); on[:, 3] = True
        with torch.no_grad():
            v = [m.velocity(x, zero, k, torch.full((2,), 0.5), H, Hm, b['mel_mask'], b['speaker']) for k in (on, on & False)]
        self.assertEqual(m.inp.in_features, 2 * V.N_MELS + 1)
        self.assertGreater(float((v[0] - v[1]).abs().max()), 1e-4)

    def test_keep_in_training(self):
        b, seen = toy_batch(), []
        for drop in (0.0, 1.0):
            m = tiny('mmdit_flow', cond_drop=0.0, prompt_drop=drop)
            real = m.dit_states
            with mock.patch.object(m, 'dit_states', lambda x, cond, keep, *r: (seen.append((cond, keep)), real(x, cond, keep, *r))[1]):
                run_loss(m, b, torch.Generator().manual_seed(2))
        (cond, keep), (cond1, keep1) = seen
        self.assertTrue(keep.any() and not (keep & ~b['mel_mask']).any())
        self.assertTrue(torch.equal(cond, b['mel'] * keep[..., None]))
        self.assertFalse(keep1.any() or cond1.any())

    def test_pci_pins_the_prompt(self):
        s = self.m.fm.sigma_min
        for solver, n_calls in (('euler', 5), ('midpoint', 10)):
            for cfg_scale in (1.0, 2.0):
                calls, x0, out = self.record(solver=solver, cfg_scale=cfg_scale)
                self.assertEqual(len(calls), n_calls)
                for x, cond, keep, t in calls:
                    want = (1 - (1 - s) * t) * x0[:, :self.Tp] + t * self.prompt
                    for part in x.split(2):                                   # conditional rows, then the unconditional ones
                        self.assertTrue(torch.allclose(part[:, :self.Tp], want, atol=1e-5))
                    self.assertTrue(keep[:2, :self.Tp].all() and not keep[:2, self.Tp:].any())
                    self.assertFalse(keep[2:].any() or cond[2:].any())        # guidance: the prompt is hidden, the keep bits too
                self.assertEqual([len(o) for o in out], [40 - self.Tp, 33 - self.Tp])

    def test_pci_off_drifts_and_no_prompt_is_unchanged(self):
        calls, x0, _ = self.record(pci=False)
        x, _, _, t = calls[-1]
        want = (1 - (1 - self.m.fm.sigma_min) * t) * x0[:, :self.Tp] + t * self.prompt
        self.assertGreater(float((x[:2, :self.Tp] - want).abs().max()), 0.1)
        a, b = (self.record(prompt_mel=None, pci=p)[2] for p in (True, False))
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(a, b)))

    def test_solver_returns_the_prompt(self):
        fm, x0, x1 = V.FlowMatching(), torch.randn(2, 9, 5), torch.randn(2, 9, 5)
        for solver in ('euler', 'midpoint'):
            x = fm.solve(lambda x, t, guided: (x1 - x0, None), x0, 6, solver, prompt=x1[:, :4])
            self.assertTrue(torch.equal(x[:, :4], x1[:, :4]))
            self.assertTrue(torch.allclose(x, x1, atol=1e-5))


class TestCTC(unittest.TestCase):
    def test_leaves_out_what_cannot_be_aligned(self):
        torch.manual_seed(0)
        text = torch.tensor([[20, 21, 22, 0], [20, 20, 20, 0], [20, 21, 22, 23], [0, 0, 0, 0]])
        tlen, in_len = torch.tensor([3, 3, 4, 0]), torch.tensor([6, 4, 3, 6])      # fits | needs 5 with blanks | 3 < 4 | empty
        logits = torch.randn(4, 6, 32, requires_grad=True)
        loss = V.char_ctc_loss(logits, in_len, text, tlen)
        ref = F.ctc_loss(logits[:1].log_softmax(-1).transpose(0, 1), text[:1], in_len[:1], tlen[:1])
        self.assertAlmostEqual(loss.item(), ref.item(), places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all() and logits.grad[0].abs().sum() > 0)
        self.assertEqual(float(logits.grad[1:].abs().sum()), 0.0)
        logits.grad = None
        none = V.char_ctc_loss(logits, in_len[1:].repeat(2)[:4], text[1:2].repeat(4, 1), torch.tensor([3, 3, 3, 3]) * 9)
        none.backward()                                                              # no clip left: zero, but still has a graph
        self.assertEqual((none.item(), float(logits.grad.abs().sum())), (0.0, 0.0))

    def test_models(self):
        for kind in ('ar_flow', 'mmdit_flow'):
            for frames, has_ctc in ((200, True), (12, False)):                       # 12 frames for 9-20 characters: too short
                with self.subTest(kind=kind, frames=frames):
                    b = toy_batch()
                    b['mel'], b['mel_mask'] = torch.randn(4, frames, V.N_MELS), torch.ones(4, frames, dtype=torch.bool)
                    if not has_ctc:
                        b['text'] = torch.randint(16, 73, (4, 20)); b['text_mask'] = torch.ones(4, 20, dtype=torch.bool)
                    m = tiny(kind, noise=0.02, ctc_weight=0.1, cond_drop=0.0)
                    out = run_loss(m, b, torch.Generator().manual_seed(0))
                    self.assertTrue(torch.isfinite(out['loss']))
                    self.assertEqual(float(out['ctc']) > 0, has_ctc)
                    out['loss'].backward()
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
                    self.assertEqual(float(m.ctc_head.weight.grad.abs().sum()) > 0, has_ctc)
                    rest = out['flow'] + (out['stop'] if kind == 'ar_flow' else 0.1 * out['dur'])
                    self.assertAlmostEqual(float(out['loss']), float(rest + 0.1 * out['ctc']), places=4)

    def test_text_dropped_rows_and_dual_ar(self):
        b = toy_batch()
        b['mel'], b['mel_mask'] = torch.randn(4, 200, V.N_MELS), torch.ones(4, 200, dtype=torch.bool)
        out = run_loss(tiny('mmdit_flow', ctc_weight=0.1, cond_drop=1.0), b)
        self.assertEqual(float(out['ctc']), 0.0)                                     # the unconditional model never learns text
        with self.assertRaises(ValueError):
            tiny('dual_ar_mimi16', ctc_weight=0.1)

    def test_input_noise_only_in_training(self):
        m, b = tiny('ar_flow', noise=0.05, input_noise=0.5), toy_batch()
        stop = lambda seed: float(run_loss(m, b, torch.Generator().manual_seed(seed))['stop'])
        self.assertNotEqual(stop(0), stop(1))
        m.eval()
        self.assertEqual(stop(0), stop(1))


class TestLab(unittest.TestCase):
    """exp/lab_v4_codec.py: which sentences it scores, its flags, and a real (tiny) training run with a resume."""
    ITEMS = [dict(text=str(i)) for i in range(495)]

    def test_score_never_leaves_pick(self):
        pick = list(range(0, 495, 5))
        sel = L4.score_items(self.ITEMS)
        self.assertEqual([i for i, _ in sel], pick)
        self.assertEqual([it for _, it in sel], self.ITEMS[::5])
        for n in (1, 25, 50, 98, 99, 100, 495):
            idx = [i for i, _ in L4.score_items(self.ITEMS, 'pick', n)]
            self.assertEqual(len(set(idx)), min(n, 99))
            self.assertLessEqual(set(idx), set(pick))
        self.assertEqual([i for i, _ in L4.score_items(self.ITEMS, 'pick25')], list(range(0, 495, 20)))

    def test_held_needs_permission(self):
        base = ['--model', 'ar_flow', '--score', '99']
        for split in ('held', 'full'):
            with self.assertRaises(PermissionError):
                L4.score_items(self.ITEMS, split, 99)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
                L4.parse_args(base + ['--split', split])
            self.assertIn('--allow_held', err.getvalue())
            self.assertEqual(L4.parse_args(base + ['--split', split, '--allow_held']).split, split)
        a = L4.parse_args(base)
        self.assertEqual((a.split, a.allow_held), ('pick', False))
        self.assertEqual(len(L4.score_items(self.ITEMS, 'held', 999, allow_held=True)), 396)

    def test_flags(self):
        a = L4.parse_args(['--model', 'ar_flow'])
        self.assertEqual((a.opt, a.canon, a.mhc_lanes, a.ctc_weight, a.input_noise), ('muon', False, 1, 0.0, 0.0))
        for bad in (['--model', 'dual_ar_mimi16', '--ctc_weight', '0.1'], ['--model', 'mmdit_flow', '--input_noise', '0.1'],
                    ['--model', 'ar_flow', '--mhc_lanes', '0'], ['--model', 'ar_flow', '--opt', 'sgd']):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                L4.parse_args(bad)

    def test_launcher_flags_are_valid(self):
        # reads exp/run_v4_bakeoff.sh and gives its command lines to the real parsers (nothing is run)
        sh = read('exp/run_v4_bakeoff.sh').replace('\\\n', ' ')
        flags = lambda text: shlex.split(re.sub(r'\$(\w+)', lambda m: env.get(m.group(1), m.group(1)), text))
        env = dict(FRONTIER=re.search(r'^FRONTIER="(.*)"$', sh, re.M).group(1), STEPS='6000')
        common = flags(re.search(r'lab_v4_codec\.py --run "\$name" --model "\$model" (.*) "\$@"', sh).group(1))
        got = {}
        for name, model, extra in re.findall(r'^\s*(\w+)\)\s+train \$x (\w+)(.*?);;', sh, re.M):
            a = L4.parse_args(['--run', name, '--model', model] + common + flags(extra))
            self.assertEqual((a.preset, a.steps, a.split, a.score, a.allow_held, a.alania, a.opt),
                             ('small', 6000, 'pick', 99, False, [1, 21], 'normuon'))
            got[name] = (a.model, a.canon, a.mhc_lanes, a.ctc_weight, a.input_noise)
        self.assertEqual(got, dict(ar_flow_base=('ar_flow', False, 1, 0.0, 0.05), ar_flow_frontier=('ar_flow', True, 4, 0.1, 0.05),
                                   mmdit_flow_frontier=('mmdit_flow', True, 4, 0.1, 0.0),
                                   dual_ar_mimi16=('dual_ar_mimi16', False, 1, 0.0, 0.0)))
        a = bench.parse_args(flags(re.search(r'exp/bench\.py (--ckpt.*?) \|\|', sh).group(1)))
        self.assertEqual((a.split, a.seeds, a.device, a.allow_held), ('pick', [0, 1, 2], 'cuda', False))
        (_, base), (_, B) = (bench.parse_config(c, {}) for c in a.config)
        self.assertEqual(base, dict(cfg_scale=1.5))
        measured = json.loads(read('exp/bench_s0_pick25.json'))['results']['B']['config']
        self.assertEqual(B, {k: measured[k] for k in B})                       # setting B as measured on pick25

    def test_train_stop_resume(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(f'{d}/wavs')
            with open(f'{d}/wavs/metadata.jsonl', 'w', encoding='utf-8') as f:
                for i in range(12):
                    L4.lab.save_wav(f'{d}/wavs/{i}.wav', (0.1 * rng.standard_normal(24000 + 1000 * i)).astype(np.float32))
                    f.write(json.dumps(dict(id=str(i), text='merhaba ' + 'abcdefghijkl'[i])) + '\n')
            args = ['--model', 'ar_flow', '--preset', 'tiny', '--run', 't', '--wavdir', f'{d}/wavs', '--cache', f'{d}/cache', '--out', d,
                    '--steps', '4', '--eval_every', '2', '--log_every', '1', '--batch_seconds', '6', '--warmup', '1', '--no_leak_check',
                    '--device', 'cpu', '--opt', 'normuon', '--canon', '--mhc_lanes', '2', '--ctc_weight', '0.1', '--input_noise', '0.05']
            real, quiet = L4.wsd_factor, contextlib.redirect_stdout(io.StringIO())
            def lost(step, *r):
                if step == 3:
                    raise ConnectionError('session lost')
                return real(step, *r)
            with quiet, mock.patch.object(L4, 'wsd_factor', lost), self.assertRaises(ConnectionError):
                L4.main(args)
            with quiet, self.assertRaises(SystemExit):                        # other settings must not load this checkpoint
                L4.main(args[:args.index('--canon')] + args[args.index('--canon') + 1:])
            with quiet:
                _, res = L4.main(args)
            self.assertIn('resumed at step 2', read(f'{d}/t.log'))
            self.assertEqual([h['step'] for h in res['hist']], [2, 4])
            self.assertTrue(math.isfinite(res['hist'][-1]['val_ctc']) and math.isfinite(res['hist'][-1]['val_flow']))
            self.assertEqual(json.loads(read(f'{d}/results_v4.json'))['t']['opt'], 'normuon')
            self.assertEqual([f for f in os.listdir(d) if f.endswith(('.part', '_resume.pt'))], [])
            m, _ = L4.load_run(f'{d}/t.pt')
            self.assertEqual((m.c.canon, m.c.mhc_lanes, m.c.ctc_weight), (True, 2, 0.1))


if __name__ == '__main__':
    unittest.main()
