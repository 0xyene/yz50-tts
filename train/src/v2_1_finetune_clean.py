# %%
# TTS v2 - 1: kendi sesime fine-tune, yalnız temiz okuma kayıtlarıyla
# v1 (04c) aynı ME etiketiyle gürültülü video sesimi de görüyordu (x2, ~5 saat; temiz okuma x20, ~5 saat).
# Yalnız video sesiyle eğitilen model WER'de %18,8'e çıkmıştı, temiz okumayla eğitilen %8,4. Burada video sesi yok, gerisi 04c ile aynı.
# Ön eğitilmiş modelden başlar. Veri: 3 Alania dosyası + okuma kayıtlarım (15 dk, birebir metin, x20). Etiket: ME.
# Drive'da gerekli: yz50-demo-day/ckpt/pretrain_last.pt, tokens/alania/train_*.npz, tokens/me_read/train_read.npz + val.npz
# Yarıda kesilirse baştan çalıştır: son checkpoint'ten devam eder. Sonra: v2_2_blend_eval.ipynb

# %% [colab]
from google.colab import drive
drive.mount('/content/drive')

# %%
import os, math, time, glob, json, wave
import numpy as np, torch, torch.nn as nn
import torch.nn.functional as F
from transformers import MimiModel

# %% [include common.py]

# %% [config]
ROOT = '/content/drive/MyDrive/yz50-demo-day'
TOK_DIR = f'{ROOT}/tokens/alania'
RUN = 'v2_clean'
INIT_FROM = f'{ROOT}/ckpt/pretrain_last.pt'
MAX_FILES, EXTRA = 3, [(f'{ROOT}/tokens/me_read', 20)]   # okuma x20, video sesi yok
VAL_PATH = f'{ROOT}/tokens/me_read/val.npz'           # val loss temiz okuma kayıtlarımda ölçülür
BLOCK = 2048
N_LAYER, N_HEAD, N_EMBD, DROPOUT = 12, 12, 768, 0.1
BATCH = 16
MAX_STEPS, WARMUP = 1500, 100
MAX_LR, MIN_LR, WEIGHT_DECAY = 5e-5, 5e-6, 0.1
EVAL_EVERY, VAL_BATCHES, CKPT_EVERY = 100, 20, 500
SAVE_EVERY = 100                          # her 100 adımda ckpt/v2_clean_stepNNNNN.pt (bf16, ~200 MB)
SAMPLE_TEXTS = ['Merhaba, ben Alperen ve bu model benim sesimle konuşuyor.',
                'Bu sesi kaydetmedim, bu sesi modelim üretti.',
                'Hesabınıza bin iki yüz elli lira yatırılmıştır.',
                'Beş bin iki yüz kırk üç numaralı dosyanız onaylandı.']
SAMPLE_TAG, SAMPLE_SECONDS, TEMP, TOP_K = ME, 8, 0.8, 80
DEVICE, COMPILE, AMP = 'cuda', True, True

# %% [include data.py]

# %% [include model.py]

# %% [include setup.py]

# %% [include speak.py]

# %% [include evalckpt.py]

# %% [include train.py]

