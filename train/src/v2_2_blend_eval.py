# %%
# TTS v2 - 2: checkpoint karışımı + seçim
# Fine-tune sesi bana benzetirken netliği bozuyor (v1: WER %12,2, ön eğitim: %3,8). Karışım, iki modelin ağırlıklarını eğitimsiz birleştirir:
#   ağırlık = (1 - a) * ön eğitim + a * fine-tune
# Seçim: Freya-TR-Eval'in her 5. cümlesi (99). Doğrulama: seçimde kullanılmayan 396 cümlede v1 ile karşılaştırma.
# v2_1 koşulmadan da çalışır: eksik checkpoint'ler atlanır. Yarıda kalırsa yeniden çalıştır, ölçülenler atlanır.

# %% [colab]
!pip -q install faster-whisper jiwer nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
# faster-whisper (CTranslate2) CUDA 12 kütüphanelerini arar; Colab'ın yeni imajında yoklar -> pip'ten gelenleri önceden yükle
import ctypes, glob, site
_libs = [p for d in site.getsitepackages() for pat in ('nvidia/cublas/lib/libcublasLt.so.12', 'nvidia/cublas/lib/libcublas.so.12', 'nvidia/cudnn/lib/libcudnn*.so.9')
         for p in sorted(glob.glob(f'{d}/{pat}'))]
for _ in range(2):                                     # cuDNN parçaları birbirine bağlı: iki tur dene
    for p in _libs:
        try: ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
        except OSError: pass
print(len(_libs), 'CUDA 12 kütüphanesi yüklendi')
from google.colab import drive
drive.mount('/content/drive')

# %%
import os, re, json, time, wave, glob
import numpy as np, torch, torch.nn as nn
import torch.nn.functional as F
from transformers import MimiModel, AutoFeatureExtractor, WavLMForXVector
from huggingface_hub import hf_hub_download, HfApi
from scipy.signal import resample_poly
from jiwer import wer, cer, process_words

# %% [include common.py]

# %% [config]
ROOT = '/content/drive/MyDrive/yz50-demo-day'
PRE = f'{ROOT}/ckpt/pretrain_last.pt'
V1 = 'finetune_c_step01500'               # canlı sürüm
STEPS = [300, 600, 900, 1200, 1500]       # v2_clean'in karışımsız ölçülecek adımları
ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9]        # fine-tune ağırlığı
BLEND = [V1, 'v2_clean_step01500']        # ön eğitimle karıştırılacak checkpoint'ler
SIM_SLACK = 0.005                         # v1'in ses benzerliğinden en çok bu kadar düşük olabilir
READ_DIR = f'{ROOT}/tokens/me_read'
EVERY, N_REF = 5, 40
DEMO_TEXT = 'Merhaba, ben Alperen ve bu model benim sesimle konuşuyor.'
LIMIT = None
MAX_SECONDS, TEMP, TOP_K, SEED = 15, 0.8, 80, 0
ASR, WHISPER, SV_MODEL = 'faster-whisper', 'large-v3', 'microsoft/wavlm-base-plus-sv'
DEVICE, AMP = 'cuda', True
BLOCK, N_LAYER, N_HEAD, N_EMBD, DROPOUT = 2048, 12, 12, 768, 0.0     # yalnız model.py için; asıl ayar checkpoint'ten
UPLOAD, HF_REPO = False, 'oxyene/yz50-tts'     # True: son hücre kazananı YENİ dosya adıyla yükler

# %% [include model.py]

# %% [include evalcore.py]

# %%
# Konuşmacı modeli + referans: okuma kayıtlarımın Mimi'den geçmiş hâli
fe = AutoFeatureExtractor.from_pretrained(SV_MODEL); sv = WavLMForXVector.from_pretrained(SV_MODEL).to(DEVICE).eval()
@torch.no_grad()
def embed(wavs):
    x = [resample_poly(a, 2, 3).astype(np.float32) for a in wavs]                 # 24 kHz -> 16 kHz
    out = []
    for i in range(0, len(x), 16):
        inp = fe(x[i:i + 16], sampling_rate=16000, return_tensors='pt', padding=True).to(DEVICE)
        out.append(F.normalize(sv(**inp).embeddings, dim=-1).float().cpu())
    return torch.cat(out)
@torch.no_grad()
def decode_clips(path, n):
    d = np.load(path); t, l = d['tokens'], d['lens']; st = np.concatenate([[0], np.cumsum(l)[:-1]]); wavs = []
    for k in np.linspace(0, len(l) - 1, min(n, len(l))).astype(int):
        q = t[st[k]:st[k] + l[k]].astype(np.int64); s = int(np.argmax(q == SEP)); a = q[s + 1:-1] - AUDIO_BASE
        m = len(a) // N_CB; codes = torch.tensor(a[:m * N_CB] % CB_SIZE, device=DEVICE).view(m, N_CB).T[None]
        wavs.append(mimi.decode(codes).audio_values[0, 0].float().cpu().numpy())
    return wavs
ref = F.normalize(embed(decode_clips(f'{READ_DIR}/train_read.npz', N_REF)).mean(0), dim=-1)
sim_real = float((embed(decode_clips(f'{READ_DIR}/val.npz', 13)) @ ref).mean())
print(f'tavan: gerçek okumalarım (val, eğitimde yok) -> benzerlik {sim_real:.3f}')

# %%
# Adaylar: (ad, fine-tune checkpoint'i, a). a = 1 karışımsız, a = 0 ön eğitim
def ck_path(n): return f'{ROOT}/ckpt/{n}.pt'
cands = [('pretrain', None, 0.0), (V1, V1, 1.0)] + [(f'v2_clean_step{s:05d}',) * 2 + (1.0,) for s in STEPS]
cands += [(f'{n}_a{round(a * 100):02d}', n, a) for n in BLEND for a in ALPHAS]
missing = {n for _, n, _ in cands if n and not os.path.exists(ck_path(n))}
if missing: print('yok, atlanacak:', sorted(missing))
cands = [c for c in cands if c[1] not in missing]
assert V1 not in missing, 'v1 checkpoint yok: karşılaştırma yapılamaz'

pre = torch.load(PRE, map_location='cpu')
cfg0 = dict(pre['cfg'], dropout=0.0); pre = {k: v.float() for k, v in pre['model'].items()}
def weights(src, a):
    if src is None: return pre
    ft = {k: v.float() for k, v in torch.load(ck_path(src), map_location='cpu')['model'].items()}
    return ft if a == 1.0 else {k: torch.lerp(pre[k], ft[k], a) for k in pre}
def build(src, a):
    m = GPT(cfg0).to(DEVICE).eval(); m.load_state_dict(weights(src, a)); return m

def measure(model, sel, tag):
    # cümle başına kelime hatası da döner: doğrulamada iki model aynı cümlelerde karşılaştırılır
    wavs, groups = [None] * len(sel), {}
    for i, it in enumerate(sel): groups.setdefault(len(encode_text(it['text'])), []).append(i)
    for ids in groups.values():
        for i, a in zip(ids, speak_batch(model, [sel[i]['text'] for i in ids], tag)[0]): wavs[i] = a
    refs = [normalize_tr(it['text']) for it in sel]; hyps = [normalize_tr(transcribe(a)) or '-' for a in wavs]
    err = []
    for r, h in zip(refs, hyps):
        o = process_words(r, h); err.append([o.substitutions + o.deletions + o.insertions, len(r.split())])
    return dict(wer=wer(refs, hyps), cer=cer(refs, hyps), sim=float((embed(wavs) @ ref).mean()), n=len(sel), err=err)

# %%
# Seçim: 99 cümle
OUTD = f'{ROOT}/eval/v2'; OUTJ = f'{OUTD}/blend.json'; os.makedirs(OUTD, exist_ok=True)
res = json.load(open(OUTJ)) if os.path.exists(OUTJ) else {}
def keep(key, r):
    res[key] = r
    with open(OUTJ + '.part', 'w') as f: json.dump(res, f, ensure_ascii=False, indent=1)
    os.replace(OUTJ + '.part', OUTJ)
sel_items = items[::EVERY]; held = [it for i, it in enumerate(items) if i % EVERY]
for name, src, a in cands:
    if name in res: continue
    t0, tag = time.time(), MALE if src is None else ME
    model = build(src, a); r = measure(model, sel_items, tag)
    save_wav(f'{OUTD}/{name}.wav', speak_batch(model, [DEMO_TEXT], tag)[0][0])
    keep(name, r); del model
    if DEVICE == 'cuda': torch.cuda.empty_cache()
    print(f'{name:32s} WER {r["wer"]:6.1%} | CER {r["cer"]:6.1%} | benzerlik {r["sim"]:.3f} | {time.time() - t0:.0f} sn')

# %%
# Kazanan: benzerliği v1'e yakın adaylar içinde en düşük WER
print(f'{"aday":32s} {"WER":>7s} {"CER":>7s} {"benzerlik":>10s}   (gerçek okumalarım: {sim_real:.3f})')
for name, _, _ in cands: r = res[name]; print(f'{name:32s} {r["wer"]:7.1%} {r["cer"]:7.1%} {r["sim"]:10.3f}')
ok = [c for c in cands if c[1] and res[c[0]]['sim'] >= res[V1]['sim'] - SIM_SLACK]      # v1 her zaman listede
win = min(ok, key=lambda c: (res[c[0]]['wer'], -res[c[0]]['sim']))
print('kazanan:', win[0], '(v1\'i geçen aday yok)' if win[0] == V1 else '')

# %%
# Doğrulama: seçimde görülmeyen cümleler, v1 ile aynı cümlelerde. Fark için %95 güven aralığı (cümle bazlı bootstrap).
better = False
if win[0] != V1:
    for name, src, a in [(V1, V1, 1.0), win]:
        if name + '|held' not in res:
            model = build(src, a); keep(name + '|held', measure(model, held, ME)); del model
        r = res[name + '|held']; print(f'{name:32s} WER {r["wer"]:6.1%} | CER {r["cer"]:6.1%} | benzerlik {r["sim"]:.3f} | {r["n"]} cümle')
    e1, e2 = (np.array(res[n + '|held']['err'], float) for n in (V1, win[0]))
    ix = np.random.default_rng(0).integers(0, len(e1), (2000, len(e1)))
    d = e2[ix, 0].sum(1) / e2[ix, 1].sum(1) - e1[ix, 0].sum(1) / e1[ix, 1].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5]); better = bool(hi < 0)
    print(f'WER farkı (kazanan - v1): {100 * lo:+.1f} ... {100 * hi:+.1f} puan ->', 'v1\'den net' if better else 'fark kesin değil')

# %%
# Kaydet: uygulamanın okuduğu biçimde (bf16 + cfg), v1'den ayrı bir dosya adıyla
if win[0] != V1:
    FILE = f'tts_v2_{win[0]}.pt'; PATH = f'{ROOT}/ckpt/{FILE}'
    torch.save(dict(model={k: v.to(torch.bfloat16) for k, v in weights(win[1], win[2]).items()}, cfg=cfg0, name=win[0],
                    src=win[1], alpha=win[2]), PATH)
    print('kaydedildi:', PATH)
    try:
        from IPython.display import Audio, display
        for n in (V1, win[0]): print(n); display(Audio(f'{OUTD}/{n}.wav'))
    except ImportError: pass

# %%
# Yükle (isteğe bağlı): UPLOAD = True yap, bu hücreyi çalıştır. HF'de bulunan bir dosyanın üstüne asla yazmaz.
if UPLOAD and better:
    from huggingface_hub import login
    login(); api = HfApi()
    assert FILE not in api.list_repo_files(HF_REPO), f'{FILE} zaten var: üstüne yazılmaz'
    api.upload_file(path_or_fileobj=PATH, path_in_repo=FILE, repo_id=HF_REPO, commit_message=f'TTS v2: {FILE}')
    print('yüklendi:', FILE, '| denemek için: CKPT_FILE=' + FILE)
elif UPLOAD: print('yüklenmedi: kazanan v1\'den kesin olarak net değil')
