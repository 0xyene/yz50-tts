# Benchmark harness and sampler checks: tiny random models, no downloads, a few seconds on a CPU.
#   python3 -m unittest tests/test_bench.py
import ast, contextlib, io, os, sys, unittest
import numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'exp'))
import lab, bench
v3 = bench.load_v3()
K, CB, AB = 8, lab.CB_SIZE, lab.AUDIO_BASE
FR = 5                                                              # frames per test clip

def tiny(mod, **over):
    c = lab.get_cfg('best', **dict(dict(n_layer=2, n_embd=64, n_head=4, block=256), **over))
    torch.manual_seed(0); m = mod.FlatLM(c).eval()
    with torch.no_grad(): m.wte.weight.mul_(12)                     # sharper than a fresh model, so guidance and min-p change something
    return m
def prompt(text): return [lab.BOS, lab.ME] + lab.encode_text(text) + [lab.SEP]
def g(seed=0): return torch.Generator().manual_seed(seed)
P1, P2 = prompt('merhaba dünya'), prompt('bugün hava çok güzel')

@torch.no_grad()
def legacy_generate(s, prompts, max_frames, temp, top_k, gen, cfg_scale=1.0):
    # frozen copy of FlatLM.generate as of commit e0c8944, before cfg_cb0 / min_p / rep_penalty
    K, B = s.K, len(prompts)
    caches = s.trunk.new_caches()
    x = torch.tensor(prompts); P = x.shape[1]
    n_max = min(max_frames * K, s.c['block'] - P - 1) // K * K
    guide = cfg_scale != 1.0
    if guide:
        ucaches = s.trunk.new_caches()
        ulog = s.head(s.hidden(torch.tensor([[p[0], p[1], lab.SEP] for p in prompts]), ucaches, 0)[:, -1]).float()
    def mix(c_, u_): return u_ + cfg_scale * (c_ - u_) if guide else c_
    logits = mix(s.head(s.hidden(x, caches, 0)[:, -1]).float(), ulog if guide else None)
    out = torch.zeros(B, n_max, dtype=torch.long); done = torch.full((B,), n_max, dtype=torch.long)
    for n in range(n_max):
        k = n % K; lo = AB + k * CB
        mask = torch.full_like(logits, float('-inf')); mask[:, lo:lo + CB] = 0
        if k == 0 and n >= K: mask[:, lab.EOS] = 0
        v, ix = torch.topk((logits + mask) / temp, top_k)
        tok = ix.gather(1, torch.multinomial(F.softmax(v, -1), 1, generator=gen))
        done[(tok[:, 0] == lab.EOS) & (done == n_max)] = n
        out[:, n] = tok[:, 0]
        if bool((done < n_max).all()): break
        clog = s.head(s.hidden(tok, caches, P + n)[:, -1]).float()
        if guide: ulog = s.head(s.hidden(tok, ucaches, 3 + n)[:, -1]).float()
        logits = mix(clog, ulog if guide else None)
    return [((out[i, :int(done[i]) // K * K] - AB).view(-1, K) % CB).numpy() for i in range(B)]

def tree(path):
    with open(os.path.join(ROOT, path), encoding='utf-8') as f: return ast.parse(f.read()).body
def source(path, names):
    # the code of each class/function without comments and spacing
    return {n.name: ast.dump(n) for n in tree(path)
            if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names}

class Parity(unittest.TestCase):
    NAMES = ('Attn', 'MLP', 'Block', 'Trunk', 'make_norm', 'rope_tables', 'apply_rope', 'init_weights',
             'cfg_scales', 'guide_logits', 'penalize_seen', 'sample_top')
    def test_same_code(self):
        a, b = source('src/model_v3.py', self.NAMES), source('exp/lab.py', self.NAMES)
        self.assertEqual(set(a), set(self.NAMES)); self.assertEqual(set(b), set(self.NAMES))
        for n in self.NAMES: self.assertEqual(a[n], b[n], f'{n} differs between src/model_v3.py and exp/lab.py')
    def test_same_generate_and_output(self):
        def gen_src(path):
            c = next(n for n in tree(path) if isinstance(n, ast.ClassDef) and n.name == 'FlatLM')
            return next(ast.dump(n) for n in c.body if isinstance(n, ast.FunctionDef) and n.name == 'generate')
        self.assertEqual(gen_src('src/model_v3.py'), gen_src('exp/lab.py'))
        a, b = tiny(v3), tiny(lab); b.load_state_dict(a.state_dict())
        x = torch.tensor([P1])
        self.assertTrue(torch.equal(a.hidden(x), b.hidden(x)))
    def test_mask_and_cache_together(self):
        # the staged Attn fix: a masked step must still see and extend the KV cache
        for mod in (lab, v3):
            m = tiny(mod); x = torch.tensor([P1]); T = x.shape[1]; c = m.trunk.new_caches()
            with torch.no_grad():
                full = m.hidden(x)
                m.hidden(x[:, :-1], c, 0, torch.ones(T - 1, T - 1, dtype=torch.bool).tril()[None, None])
                last = m.hidden(x[:, -1:], c, T - 1, torch.ones(1, 1, 1, T, dtype=torch.bool))
            self.assertEqual(c[0]['k'].shape[2], T)
            self.assertTrue(torch.allclose(full[:, -1], last[:, -1], atol=1e-4))

class Text(unittest.TestCase):
    def test_thousands(self):
        for t, want in (('10.000 adım', 'on bin adım'), ('1.234.567', 'bir milyon iki yüz otuz dört bin beş yüz altmış yedi'),
                        ("Toplam 2.500'dür.", 'toplam iki bin beş yüz dür'), ('100.000.', 'yüz bin'), ('10.000,50 lira', 'on bin elli lira')):
            self.assertEqual(bench.normalize_tr_fixed(t), want)
        self.assertEqual(lab.normalize_tr('10.000 adım'), 'on sıfır adım')             # the old number stays reproducible
    def test_legacy_parity(self):
        for t in ('Merhaba, dünya!', 'IŞIK İstanbul', 'Saat 12.30 oldu', '02.09.2024 tarihinde', '3,5 lira', '0.500', '192.168.1.100', '1500 kişi', 'Yıl 2024.', '1234.567', ''):
            self.assertEqual(bench.normalize_tr_fixed(t), lab.normalize_tr(t), t)
    def test_word_errors(self):
        self.assertEqual(bench.word_errors('bir iki üç', 'bir uç üç dört'), (2, 3, ['iki -> uç', '+dört']))
        self.assertEqual(bench.word_errors('bir iki', 'bir iki'), (0, 2, []))

class Sampler(unittest.TestCase):
    def same(self, a, b): self.assertEqual(len(a), len(b)); [np.testing.assert_array_equal(x, y) for x, y in zip(a, b)]
    def test_defaults_are_legacy(self):
        for mod in (lab, v3):
            m = tiny(mod)
            for cfg in (1.0, 1.5):
                old = legacy_generate(m, [P1, P1], FR, 0.8, 80, g(), cfg)
                self.same(old, m.generate([P1, P1], FR, 0.8, 80, g(), cfg))
                self.same(old, m.generate([P1, P1], FR, 0.8, 80, g(), cfg, cfg_cb0=None, min_p=0.0, rep_penalty=1.0))
                self.same(old, m.generate([P1, P1], FR, 0.8, 80, g(), cfg, cfg_cb0=cfg))     # the same scale given twice
                if mod is lab: self.same(old, m.generate_padded([P1, P1], FR, 0.8, 80, g(), cfg))
                else: self.same(legacy_generate(m, [P1], FR, 0.8, 80, g(), cfg), [v3.generate_fast(m, P1, FR, 0.8, 80, g(), cfg)])
    def test_all_paths_agree_when_on(self):
        a, b = tiny(lab), tiny(v3); b.load_state_dict(a.state_dict())
        for kw in (dict(cfg_scale=1.0, cfg_cb0=2.0), dict(cfg_scale=1.2, cfg_cb0=2.0, min_p=0.05, rep_penalty=1.05),
                   dict(cfg_scale=2.0, cfg_cb0=1.0, rep_penalty=1.5, rep_window=2)):
            want = a.generate([P1], FR, 0.8, 80, g(3), **kw)
            self.same(want, b.generate([P1], FR, 0.8, 80, g(3), **kw))
            self.same(want, a.generate_padded([P1], FR, 0.8, 80, g(3), **kw))
            self.same(want, [v3.generate_fast(b, P1, FR, 0.8, 80, g(3), **kw)])
    def test_valid_codes_and_mixed_lengths(self):
        kw = dict(cfg_scale=1.2, cfg_cb0=2.0, min_p=0.05, rep_penalty=1.05)
        items = [{'text': 'merhaba dünya'}, {'text': 'bugün hava çok güzel'}]
        for cd in tiny(lab).generate_padded([P1, P2], FR, 0.8, 80, g(), **kw) + lab.generate_all(tiny(lab, block=1600), items, lab.ME, 0.8, 80, g(), 1.2, 'cpu', cfg_cb0=2.0, min_p=0.05):
            self.assertEqual(cd.shape[1], K); self.assertTrue(((cd >= 0) & (cd < CB)).all())
    def test_scale_goes_to_the_right_codebook(self):
        self.assertEqual(lab.cfg_scales(1.5, None), (1.5, 1.5, True)); self.assertEqual(lab.cfg_scales(1.0, None), (1.0, 1.0, False))
        self.assertEqual(lab.cfg_scales(1.0, 2.0), (2.0, 1.0, True)); self.assertEqual(lab.cfg_scales(2.0, 1.0), (1.0, 2.0, True))
        c, u = torch.tensor([[2.0]]), torch.tensor([[1.0]])
        self.assertIs(lab.guide_logits(c, u, 1.0), c); self.assertEqual(lab.guide_logits(c, u, 2.0).item(), 3.0)
        m, seen, real = tiny(lab), [], lab.guide_logits
        lab.guide_logits = lambda c_, u_, s: (seen.append(s), real(c_, u_, s))[1]
        try: m.generate([P1], 3, 0.8, 80, g(), 1.2, cfg_cb0=2.0)
        finally: lab.guide_logits = real
        self.assertEqual(seen[:2 * K], ([2.0] + [1.2] * (K - 1)) * 2)
    def test_min_p(self):
        lg = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.04, 0.01]]))
        def seen(mp): r = g(); return {lab.sample_top(lg, 1.0, 5, r, mp).item() for _ in range(2000)}
        self.assertEqual(seen(0.0), {0, 1, 2, 3, 4}); self.assertEqual(seen(0.2), {0, 1, 2})   # 0.2 * 0.5 = 0.1
        self.assertEqual(seen(1.0), {0}); self.assertEqual(seen(5.0), {0})                      # the best token always stays
    def test_penalty(self):
        lg = torch.tensor([[2.0, -2.0, 1.0, 0.5]])
        out = lab.penalize_seen(lg, torch.tensor([[0, 1, 0]]), 2.0)
        self.assertTrue(torch.equal(out, torch.tensor([[1.0, -4.0, 1.0, 0.5]]))); self.assertEqual(lg[0, 0].item(), 2.0)
    def test_penalty_only_codebook0_in_window(self):
        m, calls, real = tiny(lab), [], lab.penalize_seen
        lab.penalize_seen = lambda l, s, p: (calls.append(s.clone()), real(l, s, p))[1]
        try: cd = m.generate([P1], FR, 0.8, 80, g(), 1.5, rep_penalty=1.1, rep_window=2)[0]
        finally: lab.penalize_seen = real
        self.assertEqual([c.shape[1] for c in calls][:len(cd) - 1], [1, 2, 2, 2][:len(cd) - 1])
        for f, c in enumerate(calls[:len(cd) - 1], 1): np.testing.assert_array_equal(c[0].numpy() - AB, cd[max(0, f - 2):f, 0])
    def test_strong_penalty_stops_a_loop(self):
        # greedy sampling from a model that always wants the same codebook 0 token
        for name in ('generate', 'fast'):
            m = tiny(v3)
            with torch.no_grad(): m.wte.weight.zero_(); m.wte.weight[AB + 7, 0] = 1.0; m.wte.weight[AB + 9, 0] = 0.9
            m.trunk.nf.forward = lambda x: F.one_hot(torch.zeros(x.shape[:-1], dtype=torch.long), 64).float()
            run = (lambda **k: m.generate([P1], 4, 0.01, 1, g(), **k)[0]) if name == 'generate' else (lambda **k: v3.generate_fast(m, P1, 4, 0.01, 1, g(), **k))
            self.assertEqual(run()[:, 0].tolist(), [7, 7, 7, 7])
            self.assertEqual(run(rep_penalty=1.3, rep_window=1)[:, 0].tolist(), [7, 9, 7, 9])

class Splits(unittest.TestCase):
    ITEMS = [{'text': str(i)} for i in range(495)]
    def test_sizes(self):
        pick, p25 = bench.select(self.ITEMS, 'pick'), bench.select(self.ITEMS, 'pick25')
        self.assertEqual((len(pick), len(p25)), (99, 25)); self.assertEqual(p25, pick[::4])
        held = bench.select(self.ITEMS, 'held', allow_held=True)
        self.assertEqual(len(held), 396); self.assertFalse({i for i, _ in held} & {i for i, _ in pick})
        self.assertEqual([it for _, it in held], [it for i, it in enumerate(self.ITEMS) if i % 5])
        self.assertEqual(len(bench.select(self.ITEMS, 'full', allow_held=True)), 495)
    def test_held_refused(self):
        for sp in ('held', 'full'):
            with self.assertRaises(PermissionError): bench.select(self.ITEMS, sp)
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as e:
                bench.main(['--ckpt', 'missing.pt', '--out', 'missing.json', '--split', sp])      # stops before it opens anything
            self.assertEqual(e.exception.code, 2); self.assertIn('--allow_held', err.getvalue())
        self.assertEqual(bench.parse_args(['--ckpt', 'x', '--out', 'y', '--split', 'held', '--allow_held']).split, 'held')

class Report(unittest.TestCase):
    def test_config(self):
        base = dict(cfg_scale=1.5, cfg_cb0=None, min_p=0.0)
        self.assertEqual(bench.parse_config('A:cfg_cb0=2.0,cfg_scale=1.0', base), ('A', dict(cfg_scale=1.0, cfg_cb0=2.0, min_p=0.0)))
        self.assertEqual(bench.parse_config('base', base), ('base', base))
        with self.assertRaises(ValueError): bench.parse_config('A:cfgcb0=2', base)
    def test_summary(self):
        def row(i, hyp, e): return dict(idx=i, text='bir iki', ref='bir iki', hyp=hyp, ref_legacy='bir iki', hyp_legacy=hyp, word_err=e, words=2, sim=0.9, utmos=None,
                                        frames=25, no_eos=False, gen_s=1.0, wav_s=2.0, **{k: None if i else 1.0 for k in bench.PROSODY})
        a, b = [row(0, 'bir iki', 0), row(1, 'bir iki', 0)], [row(0, 'bir uç', 1), row(1, 'bir iki', 0)]
        s = bench.summarize(b)
        self.assertEqual((s['wer'], s['wer_legacy'], s['utmos'], s['pauses'], s['gen_rtf']), (0.25, 0.25, None, 1.0, 0.5))
        d = bench.wer_delta(b, a); self.assertEqual(d['wer'], 0.25); self.assertLessEqual(d['lo'], d['wer']); self.assertGreaterEqual(d['hi'], d['wer'])
        self.assertIn('| x | 25.00% |', bench.table({'x': dict(summary=s)}))

if __name__ == '__main__':
    unittest.main()
