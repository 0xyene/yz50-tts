# YZ50 Demo Day: sıfırdan eğitilmiş 99M parametreli Türkçe TTS, Alperen'in sesiyle.
# Metin -> GPT (Mimi ses token'ları) -> Mimi çözücü -> 24 kHz ses.
import os, re, io, wave
import numpy as np, torch, torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import MimiModel

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCK, N_LAYER, N_HEAD, N_EMBD, DROPOUT = 2048, 12, 12, 768, 0.0      # model.py için; asıl ayar checkpoint'ten
for f in ('common.py', 'model.py', 'numbers.py'):
    exec(open(os.path.join(HERE, 'src', f), encoding='utf-8').read())

MODEL_REPO = os.environ.get('MODEL_REPO', 'oxyene/yz50-tts')
CKPT_FILE = os.environ.get('CKPT_FILE', 'finetune_c_step01500.pt')
V3_FILE = os.environ.get('V3_FILE', 'tts_v3_voice_distill_step00900_a0.6_cfg1.5.pt')   # yeni v3 çıkınca yalnız burası değişir
V3_FAST = os.environ.get('V3_FAST', '0') == '1'                     # v3 için hızlı CPU örnekleyici, varsayılan kapalı
MAX_CHARS, MAX_SECONDS, TEMP, TOP_K = 200, 12, 0.8, 80
def _cpus():
    # konteyner kotası: os.cpu_count() sunucunun tüm çekirdeklerini sayar, fazla thread yavaşlatır
    for q, p in (('/sys/fs/cgroup/cpu.max', None), ('/sys/fs/cgroup/cpu/cpu.cfs_quota_us', '/sys/fs/cgroup/cpu/cpu.cfs_period_us')):
        try:
            v = open(q).read().split()
            quota, period = (v[0], v[1]) if p is None else (v[0], open(p).read().strip())
            if quota not in ('max', '-1'): return max(1, int(int(quota) / int(period)))
        except (OSError, IndexError, ValueError): pass
    try: return len(os.sched_getaffinity(0))
    except AttributeError: return os.cpu_count() or 1
N_THREADS = int(os.environ.get('TORCH_THREADS', 0)) or _cpus()
torch.set_num_threads(N_THREADS)
print(f'cpu_count={os.cpu_count()} torch_threads={N_THREADS}', flush=True)

def spell_numbers(t):                                                  # model rakam görmedi: 50 -> elli
    return re.sub(r'\d+', lambda m: ' ' + digits_to_words(int(m.group(0))) + ' ', t)

def clean(text):
    return ' '.join(spell_numbers(str(text or '')).split())[:MAX_CHARS]

def load_lm(ckpt_file=CKPT_FILE, path=None):
    ck = torch.load(path or hf_hub_download(MODEL_REPO, ckpt_file), map_location='cpu', weights_only=False, mmap=True)
    if 'mlp' in ck['cfg']:                                              # v3: exp/lab.py architecture (src/model_v3.py)
        import importlib.util
        spec = importlib.util.spec_from_file_location('model_v3', os.path.join(HERE, 'src', 'model_v3.py'))
        v3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v3)
        model = v3.FlatLM(dict(ck['cfg'], dropout=0.0)); model.v3, model.cfg_scale = True, ck.get('cfg_scale', 1.0)
    else:
        model = GPT(ck['cfg'])
    model.load_state_dict(ck['model'])                                  # fp16 ağırlıklar fp32 modele yerinde kopyalanır
    model.eval()
    if getattr(model, 'v3', False):
        model.fast = None
        if V3_FAST: v3.to_int8(model); model.fast = v3.generate_fast    # 8 bit + iki geçiş tek seferde
    return model

def load_mimi():
    return MimiModel.from_pretrained('kyutai/mimi').eval()

def load():
    return load_lm(path=os.environ.get('CKPT_PATH')), load_mimi()

@torch.no_grad()
def lm_step(model, idx, cache, pos):
    # KV önbellekli adım: yalnız yeni token'ları işler
    B, T = idx.shape
    C, nh = model.c['n_embd'], model.c['n_head']
    x = model.wte(idx) + model.wpe(torch.arange(pos, pos + T))
    for li, b in enumerate(model.h):
        q, k, v = b.attn.c_attn(b.ln_1(x)).split(C, dim=2)
        q, k, v = [t.view(B, T, nh, C // nh).transpose(1, 2) for t in (q, k, v)]
        K, V = cache[li]
        K[:, :, pos:pos + T], V[:, :, pos:pos + T] = k, v
        y = F.scaled_dot_product_attention(q, K[:, :, :pos + T], V[:, :, :pos + T], is_causal=T > 1)
        x = x + b.attn.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))
        x = x + b.mlp(b.ln_2(x))
    return model.lm_head(model.ln_f(x[:, -1])).float()

@torch.no_grad()
def synth(model, mimi, text, seed=0, temp=TEMP, top_k=TOP_K, on_step=None):
    # örnekleme kuralı eğitimdekiyle aynı: codebook maskesi, EOS yalnız kare sınırında, top-k
    prompt = [BOS, ME] + encode_text(text) + [SEP]
    if getattr(model, 'v3', False):                                     # v3 samples with classifier-free guidance
        if model.fast:
            codes = model.fast(model, prompt, int(MAX_SECONDS * FRAME_RATE), temp, top_k, torch.Generator().manual_seed(seed),
                               model.cfg_scale, on_step)
        else:
            calls, per_tok = [0], 2 if model.cfg_scale != 1.0 else 1        # yönlendirmede her token için iki geçiş
            def tick(*_):
                n = calls[0] // per_tok; calls[0] += 1
                if on_step and calls[0] % per_tok == 0 and n % 40 == 0: on_step(n)
            hook = model.head.register_forward_hook(tick)
            try:
                codes = model.generate([prompt], int(MAX_SECONDS * FRAME_RATE), temp, top_k, torch.Generator().manual_seed(seed),
                                       model.cfg_scale)[0]
            finally: hook.remove()
        if len(codes) < 2: return np.zeros(SR // 10, np.float32)
        return mimi.decode(torch.tensor(codes.T[None].astype(np.int64))).audio_values[0, 0].float().numpy()
    c = model.c; hs = c['n_embd'] // c['n_head']; P = len(prompt)
    n_max = min(int(MAX_SECONDS * TOK_PER_S), c['block'] - P) // N_CB * N_CB
    cache = [tuple(torch.zeros(1, c['n_head'], c['block'], hs) for _ in range(2)) for _ in range(c['n_layer'])]
    g = torch.Generator().manual_seed(seed)
    logits = lm_step(model, torch.tensor([prompt]), cache, 0)
    out = []
    for n in range(n_max):
        if on_step and n % 40 == 0: on_step(n)
        cb = n % N_CB; lo = AUDIO_BASE + cb * CB_SIZE
        mask = torch.full_like(logits, float('-inf')); mask[:, lo:lo + CB_SIZE] = 0
        if cb == 0 and n >= N_CB: mask[:, EOS] = 0
        v, ix = torch.topk((logits + mask) / temp, top_k)
        tok = ix.gather(1, torch.multinomial(F.softmax(v, dim=-1), 1, generator=g))
        if tok.item() == EOS: break
        out.append(tok.item() - lo)
        logits = lm_step(model, tok, cache, P + n)
    n = len(out) // N_CB
    if n < 2: return np.zeros(SR // 10, np.float32)
    codes = torch.tensor(out[:n * N_CB]).view(n, N_CB).T[None]
    return mimi.decode(codes).audio_values[0, 0].float().numpy()

def to_wav(a):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()
