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

    def test_dit_generate_cfg_prompt(self):
        b = self.b
        for kind in ('mmdit_flow', 'f5_flow'):
            m = V.build_model(kind, 'small').eval()
            prompt = torch.randn(1, 30, V.N_MELS)
            for cfg_scale in (1.0, 2.0):
                out = m.generate(b['text'], b['text_mask'], b['speaker'], prompt_mel=prompt, total_frames=torch.tensor([80, 60]),
                                 n_steps=4, cfg_scale=cfg_scale, generator=self.g)
                self.assertEqual([tuple(o.shape) for o in out], [(50, V.N_MELS), (30, V.N_MELS)])
                self.assertTrue(all(torch.isfinite(o).all() for o in out))
            out = m.generate(b['text'], b['text_mask'], b['speaker'], n_steps=2, cfg_scale=2.0, generator=self.g)
            self.assertTrue(all(o.shape[0] >= 8 for o in out))       # duration predictor path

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
            self.assertEqual((c.canon, c.mhc_lanes, c.ctc_weight, c.input_noise, c.backbone_text_drop, c.flow_repeats),
                             (False, 1, 0.0, 0.0, 0.0, 1))
            old = {k: v for k, v in V.config_to_dict(c).items() if k not in ('canon', 'mhc_lanes', 'ctc_weight', 'backbone_text_drop')}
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
                for _ in range(60 if kind == 'f5_flow' else 8):                  # its lanes take longer to stop being copies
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
                      f5_flow=dict(n_steps=2, prompt_mel=torch.randn(1, 8, V.N_MELS)),
                      dual_ar_mimi16=dict(max_frames=4))[kind]
            for o in m.generate(b['text'], b['text_mask'], b['speaker'], generator=g, **kw):
                self.assertTrue(torch.isfinite(o.float()).all(), kind)


class TestPrompt(unittest.TestCase):
    """MMDiTFlowTTS: the keep channel and prompt-consistency inference."""
    KIND = 'mmdit_flow'

    def setUp(self):
        self.b, self.m, self.Tp = toy_batch(B=2), tiny(self.KIND, noise=0.05).eval(), 12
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
            txt = m.frame_text(H, b['text_mask'].float(), b['text_mask'], b['mel_mask'])
            v = [m.velocity(x, zero, k, torch.full((2,), 0.5), H, Hm, b['mel_mask'], b['speaker'], txt) for k in (on, on & False)]
        self.assertEqual(m.inp.in_features, 2 * V.N_MELS + 1 + (0 if txt is None else m.c.text.dim))
        self.assertGreater(float((v[0] - v[1]).abs().max()), 1e-4)

    def test_keep_in_training(self):
        b, seen = toy_batch(), []
        for drop in (0.0, 1.0):
            m = tiny(self.KIND, cond_drop=0.0, prompt_drop=drop)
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


class TestPromptF5(TestPrompt):
    """The same checks for F5AlignedFlowTTS."""
    KIND = 'f5_flow'


class TestTextCFG(unittest.TestCase):
    """ARFlowTTS with backbone_text_drop: text dropout in training, two backbone streams in sampling."""

    def test_off_is_the_old_model(self):
        b = toy_batch()
        a, c = tiny('ar_flow', noise=0.05), tiny('ar_flow', noise=0.05, backbone_text_drop=0.5)
        self.assertEqual({k: v.shape for k, v in a.state_dict().items()}, {k: v.shape for k, v in c.state_dict().items()})
        g = torch.Generator().manual_seed(3)
        with mock.patch.object(a.text_enc, 'forward', wraps=a.text_enc.forward) as enc:
            run_loss(a, b, g)
        self.assertIsNone(enc.call_args.kwargs['drop'])

    def test_training_steps_and_dropped_rows(self):
        b = toy_batch()
        b['mel'], b['mel_mask'] = torch.randn(4, 160, V.N_MELS), torch.ones(4, 160, dtype=torch.bool)
        torch.manual_seed(0)
        m = V.build_model('ar_flow', 'small', backbone_text_drop=0.1, cond_drop=0.0, flow_repeats=4, ctc_weight=0.1)
        opts, losses, head_rows = V.build_optimizers(m, lr=1e-3, muon_lr=0.02, wd=0.1, opt='normuon'), [], []
        m.head.register_forward_pre_hook(lambda mod, args: head_rows.append(args[0].shape[0]))
        for seed in range(4):
            out = run_loss(m, b, torch.Generator().manual_seed(seed))
            for o in opts:
                o.zero_grad(set_to_none=True)
            out['loss'].backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
            for o in opts:
                o.step()
            losses.append(out['loss'].item())
        self.assertLess(losses[-1], losses[0], losses)
        self.assertEqual(head_rows, [4 * 40 * 4] * 4)                                # 4 clips x 40 patches x 4 noise draws

    def test_ctc_skips_exactly_the_dropped_rows(self):
        b, seen = toy_batch(), []
        m = tiny('ar_flow', noise=0.05, backbone_text_drop=0.5, ctc_weight=0.1)
        real_ctc, real_enc = V.char_ctc_loss, m.text_enc.forward
        def enc(text, mask, drop=None):
            seen.append(drop)
            return real_enc(text, mask, drop=drop)
        def ctc(logits, in_len, text, text_len):
            seen.append(text_len)
            return real_ctc(logits, in_len, text, text_len)
        kinds = set()
        with mock.patch.object(V, 'char_ctc_loss', ctc), mock.patch.object(m.text_enc, 'forward', enc):
            for seed in range(6):
                run_loss(m, b, torch.Generator().manual_seed(seed))
                drop, tlen = seen[-2:]
                kinds |= set(drop.tolist())
                self.assertEqual(tlen.tolist(), [0 if d else n for d, n in zip(drop.tolist(), b['text_mask'].sum(1).tolist())])
        self.assertEqual(kinds, {True, False})

    def test_dropped_rows_do_not_see_the_text(self):
        b, m = toy_batch(), tiny('ar_flow', noise=0.05, backbone_text_drop=1.0, cond_drop=0.0).eval()
        other = dict(b, text=torch.where(b['text_mask'], (b['text'] + 7 - 16) % 57 + 16, b['text']))
        with torch.no_grad():
            x, y = (float(run_loss(m, q, torch.Generator().manual_seed(1))['loss']) for q in (b, other))
        self.assertEqual(x, y)

    @torch.no_grad()
    def reference(self, m, b, prompt, n, cfg_scale, seed):
        """generate() written the slow way: both streams recomputed from the start at every patch, no caches, no doubled batch."""
        P, M, B = m.c.patch, m.c.n_mels, 2
        g = torch.Generator().manual_seed(seed)
        enc = [m.text_enc(b['text'], b['text_mask'], drop=d) for d in (None, torch.ones(B, dtype=torch.bool))]
        pm = prompt.reshape(1, -1, P * M).expand(B, -1, -1)
        for _ in range(n):
            hc, hu = (m.backbone_states(m.embed_inputs(pm, bos=True), H, Hm, b['speaker'])[:, -1] for H, Hm in enc)
            prev = pm[:, -1].view(B, P, M)
            vel = lambda x, t, guided: (m.head(x, t, hc, prev), m.head(x, t, hu, prev))
            x = m.fm.solve(vel, 0.7 * torch.randn(B, P, M, generator=g), 3, 'midpoint', -1.0, cfg_scale)
            pm = torch.cat([pm, x.reshape(B, 1, P * M)], 1)
        return pm[:, prompt.shape[1] // P:].reshape(B, n * P, M)

    def test_two_cached_streams_match_the_uncached_reference(self):
        b, prompt = toy_batch(B=2), torch.randn(1, 12, V.N_MELS)
        for kw in ({}, dict(canon=True, mhc_lanes=4)):
            m = tiny('ar_flow', noise=0.05, backbone_text_drop=0.1, **kw).eval()
            m.stop.weight.data.zero_(); m.stop.bias.data.fill_(-20.0)                # never stop
            gen = lambda **k: torch.stack(m.generate(b['text'], b['text_mask'], b['speaker'], max_patches=6, n_steps=3, temperature=0.7,
                                                     prompt_mel=prompt, generator=torch.Generator().manual_seed(5), **k))
            out = gen(cfg_scale=2.0)
            self.assertEqual(out.shape, (2, 24, V.N_MELS))
            self.assertLess(float((out - self.reference(m, b, prompt, 6, 2.0, 5)).abs().max()), 1e-3, kw)
            self.assertTrue(torch.equal(out, gen(cfg_scale=2.0)))                    # deterministic
            self.assertTrue(torch.equal(out, gen(cfg_scale=2.0, text_cfg=True)))     # on by itself for such a model
            self.assertFalse(torch.allclose(out, gen(cfg_scale=2.0, text_cfg=False), atol=1e-3))
            self.assertTrue(torch.equal(gen(cfg_scale=1.0), gen(cfg_scale=1.0, text_cfg=True)))      # nothing to guide

    def test_rows_and_stop_head(self):
        b = toy_batch(B=2)
        for drop, text_cfg, rows in ((0.1, None, 4), (0.1, False, 2), (0.0, None, 2), (0.0, True, 4)):
            m, seen = tiny('ar_flow', noise=0.05, backbone_text_drop=drop).eval(), dict(backbone=set(), stop=set(), head=set())
            for name, rec in seen.items():
                getattr(m, name).register_forward_pre_hook(lambda mod, args, rec=rec: rec.add(args[0].shape[0]))
            m.generate(b['text'], b['text_mask'], b['speaker'], max_patches=3, n_steps=2, cfg_scale=2.0, text_cfg=text_cfg)
            self.assertEqual(seen, dict(backbone={rows}, stop={2}, head={4}))


class TestAlignedText(unittest.TestCase):
    """F5AlignedFlowTTS: the text on the Mel timeline."""

    def setUp(self):
        self.tm = V.lengths_to_mask(torch.tensor([10, 6]), 10)
        self.mm = V.lengths_to_mask(torch.tensor([60, 30]), 60)

    def weights(self, dur):
        """align_text of one-hot characters = the alignment itself, (B, T, L)."""
        return V.align_text(torch.eye(10).expand(2, -1, -1) * self.tm[..., None], dur, self.tm, self.mm)

    def test_equal_durations_split_the_clip_evenly(self):
        a = self.weights(torch.ones(2, 10))
        self.assertTrue(torch.equal(a[0].argmax(-1), torch.arange(60) // 6))
        self.assertTrue(torch.equal(a[1, :30].argmax(-1), torch.arange(30) // 5))
        self.assertTrue(torch.allclose(a.sum(-1), self.mm.float(), atol=1e-5))       # sums to 1 inside the clip, 0 after it
        self.assertEqual(float(a[1, :, 6:].abs().sum()), 0.0)                        # padding characters are never used

    def test_monotonic_for_any_durations(self):
        torch.manual_seed(0)
        for _ in range(20):
            dur = torch.rand(2, 10) ** 4 * 30
            a = self.weights(dur)
            pos = (a * torch.arange(10.0)).sum(-1)
            self.assertGreaterEqual(float((pos[0, 1:] - pos[0, :-1]).min()), -1e-4)
            self.assertGreaterEqual(float((pos[1, 1:30] - pos[1, :29]).min()), -1e-4)
            self.assertTrue(torch.allclose(a, self.weights(dur * 7), atol=1e-4))     # only the relative durations count

    def test_follows_the_durations(self):
        dur = torch.tensor([[30.0] + [30 / 9] * 9, [5.0] * 6 + [99.0] * 4])          # the first character lasts half the clip
        a = self.weights(dur)
        self.assertEqual(int(a[0, 15].argmax()), 0)
        self.assertGreater(float((a[0, 45] * torch.arange(10.0)).sum()), 4)
        self.assertEqual(int(a[1, 29].argmax()), 5)                                  # durations of padding are ignored

    def test_gradient_reaches_durations_and_text(self):
        dur, h = torch.rand(2, 10).add(0.5).requires_grad_(), torch.randn(2, 10, 8, requires_grad=True)
        (V.align_text(h, dur, self.tm, self.mm) * torch.randn(2, 60, 8)).sum().backward()
        for g in (dur.grad, h.grad):
            self.assertTrue(torch.isfinite(g).all() and (g[0].abs().sum() > 1e-3) and float(g[1, 6:].abs().sum()) == 0)

    def test_clip_without_text_is_finite(self):
        out = V.align_text(torch.zeros(2, 10, 8), torch.zeros(2, 10), torch.zeros(2, 10, dtype=torch.bool), self.mm)
        self.assertEqual(float(out.abs().sum()), 0.0)

    def test_null_frame_and_given_durations(self):
        b, calls = toy_batch(), []
        for drop in (0.0, 1.0):
            m = tiny('f5_flow', noise=0.05, cond_drop=drop)
            real = m.dit_states
            with mock.patch.object(m, 'dit_states', lambda *a: (calls.append(a[-1]), real(*a))[1]):
                run_loss(m, b, torch.Generator().manual_seed(0))
        self.assertEqual(calls[0].shape, (4, 37, m.c.text.dim))
        self.assertTrue(torch.equal(calls[1], m.null_text_frame.expand(4, 37, -1)))
        dur = torch.rand(4, 20) * b['text_mask'] * 5
        with mock.patch.object(V, 'align_text', wraps=V.align_text) as al:
            m(b['text'], b['text_mask'], b['mel'], b['mel_mask'], b['speaker'], durations=dur)
        self.assertTrue(torch.equal(al.call_args.args[1], dur))                      # an aligner's durations win over the predicted ones

    @torch.no_grad()
    def test_sampling_aligns_like_training(self):
        b, seen = toy_batch(B=2), []
        m = tiny('f5_flow', noise=0.05).eval()
        real = m.velocity
        with mock.patch.object(m, 'velocity', lambda *a: (seen.append(a[-1]), real(*a))[1]):
            m.generate(b['text'], b['text_mask'], b['speaker'], total_frames=torch.tensor([37, 30]), n_steps=2, cfg_scale=2.0)
        H, _ = m.text_enc(b['text'], b['text_mask'])
        want = m.frame_text(H, m.dur(H[:, 1:], b['text_mask'].float()), b['text_mask'], V.lengths_to_mask(torch.tensor([37, 30]), 37))
        self.assertTrue(torch.equal(seen[0][:2], want))
        self.assertTrue(torch.equal(seen[0][2:], m.null_text_frame.expand(2, 37, -1)))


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
        for kind in ('ar_flow', 'mmdit_flow', 'f5_flow'):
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
        for kind, drop in (('mmdit_flow', dict(cond_drop=1.0)), ('f5_flow', dict(cond_drop=1.0)), ('ar_flow', dict(backbone_text_drop=1.0))):
            out = run_loss(tiny(kind, ctc_weight=0.1, **drop), b)
            self.assertEqual(float(out['ctc']), 0.0, kind)                           # the unconditional model never learns text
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
        self.assertEqual((a.backbone_text_drop, a.cond_drop, a.flow_repeats, a.eval_wer_every, a.real_frac, a.issai), (0.0, None, 1, 0, 0.0, 0.0))
        for bad in ('dual_ar_mimi16 --ctc_weight 0.1', 'mmdit_flow --input_noise 0.1', 'ar_flow --mhc_lanes 0', 'ar_flow --opt sgd',
                    'f5_flow --backbone_text_drop 0.1', 'mmdit_flow --flow_repeats 4', 'ar_flow --flow_repeats 0',
                    'ar_flow --backbone_text_drop 1.0', 'ar_flow --cond_drop 0', 'ar_flow --eval_wer_every -1',
                    'ar_flow --real_frac 0.2', 'ar_flow --issai 30 --real_frac 1', 'ar_flow --issai 30 --real_frac 0'):
            with self.subTest(bad=bad), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                L4.parse_args(['--model'] + bad.split())
        for kind in KINDS:
            self.assertEqual(L4.parse_args(['--model', kind]).temp, 0.8 if kind == 'dual_ar_mimi16' else 0.7)
            self.assertEqual(L4.is_mel(kind), kind != 'dual_ar_mimi16')
        a = L4.parse_args('--model ar_flow --backbone_text_drop 0.1 --cond_drop 0 --flow_repeats 4 --temp 0.6 --issai 30'.split())
        self.assertEqual((a.backbone_text_drop, a.cond_drop, a.flow_repeats, a.temp, a.issai, a.real_frac), (0.1, 0.0, 4, 0.6, 30.0, 0.2))
        self.assertEqual(L4.parse_args('--model ar_flow --extra_wavdir x --extra_weight 0.3'.split()).real_frac, 0.3)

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

    def test_stage1_launcher(self):
        # the command lines of exp/run_v4_stage1.sh through the real parser (nothing is run)
        sh = read('exp/run_v4_stage1.sh').replace('\\\n', ' ')
        env = dict(re.findall(r'^([A-Z_0-9]+)=\$\{\1:?-(.*)\}$', sh, re.M), AR=re.search(r'^AR="(.*)"$', sh, re.M).group(1),
                   EVAL_EVERY='500', EVAL_WER_EVERY='1000', SAVE_EVERY='1000', OUT='/o', CACHE='/c')
        self.assertEqual((env['STEPS'], env['BATCH_SECONDS'], env['ISSAI_HOURS']), ('4000', '320', '30'))
        self.assertIn('EVAL_EVERY=${EVAL_EVERY:-$(part 8)}', sh)
        self.assertIn('EVAL_WER_EVERY=${EVAL_WER_EVERY:-$(part 4)}', sh)
        self.assertIn('SAVE_EVERY=${SAVE_EVERY:-$(part 4)}', sh)
        flags = lambda text: shlex.split(re.sub(r'\$(\w+)', lambda m: env[m.group(1)], text))
        common = flags(re.search(r'--opt "\$opt" (.*) "\$@"', sh).group(1))
        got = {}
        for name, model, opt, extra in re.findall(r'^\s*(\w+)\)\s+train \$x (\w+) (\w+)(.*?);;', sh, re.M):
            a = L4.parse_args(['--run', name, '--model', model, '--opt', opt] + common + flags(extra))
            self.assertEqual((a.preset, a.steps, a.batch_seconds, a.alania, a.split, a.score, a.allow_held, a.eval_every, a.eval_wer_every, a.save_every),
                             ('small', 4000, 320.0, [1, 21], 'pick', 99, False, 500, 1000, 1000))
            self.assertEqual(a.input_noise, 0.05 if model == 'ar_flow' else 0.0)
            got[name] = (a.model, a.opt, a.canon, a.mhc_lanes, a.ctc_weight, a.backbone_text_drop, a.cond_drop, a.flow_repeats, a.issai, a.real_frac)
        off = (0.0, None, 1, 0.0, 0.0)
        self.assertEqual(got, dict(
            ar_base=('ar_flow', 'muon', False, 1, 0.0, *off), ar_normuon=('ar_flow', 'normuon', False, 1, 0.0, *off),
            ar_ctc=('ar_flow', 'muon', False, 1, 0.1, *off), ar_canon=('ar_flow', 'muon', True, 1, 0.0, *off),
            ar_mhc4=('ar_flow', 'muon', False, 4, 0.0, *off),
            ar_dual_cfg_r4=('ar_flow', 'normuon', False, 1, 0.1, 0.1, 0.0, 4, 0.0, 0.0),
            f5_flow=('f5_flow', 'normuon', True, 1, 0.05, *off), dual_ar_mimi16=('dual_ar_mimi16', 'normuon', False, 1, 0.0, *off),
            ar_real_mix=('ar_flow', 'normuon', True, 4, 0.1, 0.0, None, 1, 30.0, 0.2)))
        self.assertEqual(re.search(r'^ALL="(.*)"$', sh, re.M).group(1).split(), list(got))
        self.assertNotIn('allow_held', sh)

    def test_results_table(self):
        hist = [dict(val_loss=1.0, val_flow=0.2, gap_flow=-0.01), dict(pick25_wer=0.1)]
        score = dict(wer=0.0307, cer=0.01, utmos=3.592, pauses=1.17, cps=17.7, gen_rtf=0.1)
        t = L4.results_table(dict(codec=dict(params=43.8e6, minutes=9, hist=[dict(val_loss=5.0)], score=dict(score, wer=0.05)),
                                  no_score=dict(params=1e6, minutes=1, hist=[]), ar=dict(params=39.1e6, minutes=12.4, hist=hist, score=score))).split('\n')
        self.assertEqual(t[2], '| ar | 39.1M | 3.1% | 1.0% | 3.59 | 1.17 | 17.7 | 0.2000 | -0.0100 | 0.100 | 12 |')
        self.assertTrue(t[3].startswith('| codec | 43.8M | 5.0% |') and ' | - | - | ' in t[3])
        self.assertTrue(t[4].startswith('| no_score |'))

    @staticmethod
    def wavs(d, n=12, words='merhaba'):
        rng = np.random.default_rng(0)
        os.makedirs(d)
        with open(f'{d}/metadata.jsonl', 'w', encoding='utf-8') as f:
            for i in range(n):
                L4.lab.save_wav(f'{d}/{i}.wav', (0.1 * rng.standard_normal(24000 + 1000 * i)).astype(np.float32))
                f.write(json.dumps(dict(id=str(i), text=f'{words} ' + 'abcdefghijklmnoprstuvyz'[i])) + '\n')

    def test_real_speech_share(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as d:
            def shard(name, n):
                lens = rng.integers(20, 200, n)
                text = rng.integers(16, 70, (n, 9))
                np.savez(f'{d}/{name}.npz', feat=rng.random((lens.sum(), 4)).astype(np.float16), lens=lens.astype(np.int32),
                         text=text.reshape(-1).astype(np.int16), text_lens=np.full(n, 9, np.int32), speaker=np.full(n, 4, np.int8))
                return f'{d}/{name}.npz'
            main, small, big = shard('z_main', 900), shard('a_small', 30), shard('b_big', 2000)
            alone = L4.Clips([main])
            for real in (small, big):                                          # must be repeated | more than an epoch needs
                clips = L4.Clips([main], real_paths=[real])
                self.assertTrue(np.array_equal(clips.train_ids, alone.train_ids) and np.array_equal(clips.val_ids, alone.val_ids))
                self.assertFalse(set(clips.real_train_ids) & set(clips.real_val_ids))
                self.assertEqual(L4.mel_stats(clips), L4.mel_stats(alone))
                b = L4.Batches(clips, clips.train_ids, 2000, 0, real_ids=clips.real_train_ids, real_frac=0.2)
                epochs = []
                for _ in range(2):
                    ids = np.concatenate(b.batches); epochs.append(set(ids[ids >= 900]))
                    self.assertEqual(sorted(ids[ids < 900]), list(clips.train_ids))     # every main clip once
                    self.assertAlmostEqual(clips.lens[ids[ids >= 900]].sum() / clips.lens[ids].sum(), 0.2, delta=0.005)
                    self.assertFalse(epochs[-1] & set(clips.real_val_ids))
                    mixed = [0 < np.mean(np.array(x) >= 900) < 1 for x in b.batches]
                    self.assertGreater(np.mean(mixed), 0.8 if real == big else 0.4)     # copies of a clip cluster by length
                    b.plan()
                self.assertEqual(epochs[0] == epochs[1], real == small)
            same = [L4.Batches(c, c.train_ids, 2000, 5).batches for c in (alone, clips)]
            self.assertEqual(*[[list(map(int, x)) for x in b] for b in same])           # real_frac 0: the old order

    @staticmethod
    def issai_pairs():
        import soundfile as sf
        r = np.random.default_rng(0)
        def voice(f0, noise):                                                   # a buzz with syllables and quiet ends, 16 kHz like the corpus
            t = np.arange(int(2.4 * 16000)) / 16000
            x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12)) * (0.55 + 0.45 * np.sin(2 * np.pi * 4 * t)) * (abs(t - 1.2) < 1)
            f = io.BytesIO(); sf.write(f, (0.1 * x + noise * r.standard_normal(len(t))).astype(np.float32), 16000, format='WAV')
            return f.getvalue()
        for i in range(30):
            text = ['bu bir deneme cümlesi ' + 'abcdefghijklmnoprstuvyzabcdefg'[i], 'saat 12:30 oldu'][i == 3]
            yield f'issai:{i}', voice(110 if i % 2 else 220, 0.012 if i == 5 else 0.0005), text, None, dict(licence='MIT')

    def test_issai_gates_hours_and_leaks(self):
        from pipeline.core import LeakCheck
        logs = []
        got = list(L4.iter_issai(1, logs.append, pairs=self.issai_pairs()))
        self.assertEqual(len(got), 28)
        self.assertIn("'decimal, date or time': 1", logs[0]); self.assertIn("'noise or music': 1", logs[0])
        self.assertEqual([spk for _, _, spk in got[:3]], [L4.lab.FEMALE, L4.lab.MALE, L4.lab.FEMALE])
        x = got[0][0]()
        self.assertTrue(x.dtype == np.float32 and abs(len(x) / 24000 - 2.2) < 0.1 and abs(20 * np.log10(np.sqrt((x ** 2).mean())) + 20) < 0.5)
        some = list(L4.iter_issai(10 / 3600, logs.append, pairs=self.issai_pairs()))
        self.assertEqual(len(some), 5)                                          # 2.2 s each: stops once 10 s are in
        with tempfile.TemporaryDirectory() as d:
            src = [('issai_1h', L4.iter_issai(1, logs.append, pairs=self.issai_pairs()))]
            paths = L4.build_cache(src, d, 'ar_flow', 'cpu', LeakCheck(['Bu bir deneme cümlesi a.']), 16.0, 0, logs.append)
            self.assertEqual([os.path.basename(p) for p in paths], ['issai_1h_0000.npz'])
            with np.load(paths[0]) as z:
                self.assertEqual((len(z['lens']), z['feat'].shape[1]), (26, V.N_MELS))    # the two clips of a benchmark sentence are dropped
            # the shards can be used again as --issai_dir, other files are refused
            a = L4.parse_args(['--model', 'ar_flow', '--issai_dir', d])
            self.assertEqual(L4.real_sources(a, logs.append), ([], paths))
            np.savez(f'{d}/tokens.npz', tokens=np.zeros(3))
            with self.assertRaises(SystemExit):
                L4.real_sources(a, logs.append)

    def test_telemetry_and_real_speech_training(self):
        """A tiny run with pick25 snapshots and ISSAI speech; the judges and the vocoder are stand-ins."""
        loads, uses = [], []
        class FakeJudge:
            def __init__(self, dev, whisper, log): loads.append(torch.rand(3))       # like a real load, it draws random numbers
            @contextlib.contextmanager
            def awake(self): uses.append(1); yield self
            def hear(self, w): return 'merhaba dünya'
            def mos(self, w): return 3.0
        tone = lambda mel: (0.1 * np.sin(np.arange(24000) / 20)).astype(np.float32)
        temps, real_gen = [], V.ARFlowTTS.generate
        def gen(model, *a, temperature, **kw):
            temps.append(temperature)
            return real_gen(model, *a, temperature=temperature, **dict(kw, max_patches=2, n_steps=1))
        with tempfile.TemporaryDirectory() as d:
            self.wavs(f'{d}/wavs')
            base = ['--model', 'ar_flow', '--preset', 'tiny', '--wavdir', f'{d}/wavs', '--cache', f'{d}/cache', '--out', d, '--steps', '6',
                    '--eval_every', '2', '--batch_seconds', '6', '--warmup', '1', '--no_leak_check', '--device', 'cpu',
                    '--backbone_text_drop', '0.1', '--cond_drop', '0', '--flow_repeats', '2', '--issai', '1']
            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(L4, 'Judge', FakeJudge), \
                    mock.patch.object(L4, 'Vocoder', lambda *a: tone), mock.patch.object(V.ARFlowTTS, 'generate', gen), \
                    mock.patch.object(L4.bench, 'load_items', lambda: [dict(text='merhaba dünya')] * 495), \
                    mock.patch('pipeline.scrape.issai_pairs', self.issai_pairs):
                m0, plain = L4.main(base + ['--run', 'plain'])
                self.assertEqual((loads, uses), ([], []))
                m1, res = L4.main(base + ['--run', 'snap', '--eval_wer_every', '3', '--score', '10', '--temp', '0.6'])
            self.assertEqual((len(loads), len(uses)), (1, 3))                  # one load, used at steps 3 and 6 and for the final score
            self.assertEqual(set(temps), {0.6})
            for k, v in m0.state_dict().items():
                self.assertTrue(torch.equal(v, m1.state_dict()[k]), f'a snapshot changed the training: {k}')
            self.assertEqual([h['step'] for h in res['hist']], [2, 3, 4, 6])
            self.assertEqual([h['step'] for h in res['hist'] if 'pick25_wer' in h], [3, 6])
            last, evals = res['hist'][-1], [h for h in res['hist'] if 'val_loss' in h]
            self.assertEqual([last[f'pick25_{k}'] for k in ('wer', 'cer', 'utmos', 'pauses')], [0.0, 0.0, 3.0, 0.0])
            self.assertAlmostEqual(last['pick25_cps'], len('merhaba dünya') / 1.0, delta=0.5)
            self.assertIsNone(evals[0]['delta_val'])
            for before, e in zip(evals, evals[1:]):
                self.assertAlmostEqual(e['delta_val'], e['val_loss'] - before['val_loss'], places=3)
            for e in evals:
                self.assertAlmostEqual(e['gap_flow'], e['val_flow'] - e['train']['flow'], places=3)
                self.assertTrue(math.isfinite(e['val_real_flow']))
            s = res['score']
            self.assertEqual((s['split'], s['n'], s['temp'], s['wer'], s['pauses']), ('pick', 10, 0.6, 0.0, 0.0))
            self.assertEqual((res['real_frac'], res['batch_seconds'], res['cfg']['backbone_text_drop']), (0.2, 6.0, 0.1))
            log = read(f'{d}/snap.log')
            self.assertIn('pick25 at step 3: WER 0.0% CER 0.0% UTMOS 3.00 pauses 0.00 cps', log)
            self.assertIn('"gap_flow"', log); self.assertIn('"delta_val"', log); self.assertIn('real speech: 20% of the audio', log)
            self.assertIn('| snap |', L4.results_table(json.loads(read(f'{d}/results_v4.json'))))
            self.assertTrue(os.path.exists(f'{d}/cache/mel/issai_1h_0000.npz'))

    def test_f5_trains(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            self.wavs(f'{d}/wavs')
            _, res = L4.main(['--model', 'f5_flow', '--preset', 'tiny', '--wavdir', f'{d}/wavs', '--cache', f'{d}/c', '--out', d, '--steps', '2',
                              '--batch_seconds', '6', '--no_leak_check', '--device', 'cpu', '--opt', 'normuon', '--canon', '--ctc_weight', '0.05'])
            self.assertTrue(all(math.isfinite(res['hist'][-1][k]) for k in ('val_flow', 'val_dur', 'val_ctc', 'gap_flow')))
            m, _ = L4.load_run(f'{d}/f5_flow_tiny.pt')
            self.assertIsInstance(m, V.F5AlignedFlowTTS)

    def test_train_stop_resume(self):
        with tempfile.TemporaryDirectory() as d:
            self.wavs(f'{d}/wavs')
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
            st = torch.load(f'{d}/t_resume.pt', weights_only=False)           # as written before these settings existed
            del st['setup']['cfg']['backbone_text_drop'], st['setup']['real_frac']
            torch.save(st, f'{d}/t_resume.pt')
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
