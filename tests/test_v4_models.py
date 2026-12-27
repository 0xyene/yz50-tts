"""CPU smoke tests for exp/v4_models.py:  python3 -m unittest tests/test_v4_models.py

Small presets run real forward / backward / Muon+AdamW steps / sampling on tiny batches; large presets are built on the
meta device (no memory) to check their parameter counts.
"""
import os
import sys
import unittest
import warnings

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'exp'))
import v4_models as V  # noqa: E402

warnings.filterwarnings('ignore', category=UserWarning)
KINDS = list(V.MODELS)
RANGES = {'small': (35e6, 45e6), 'large': (250e6, 300e6)}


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


if __name__ == '__main__':
    unittest.main()
