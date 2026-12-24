# TTS v2 eğitimi

Amaç: v1'in ses benzerliğini koruyup kelime hatasını düşürmek.
v1 (`finetune_c_step01500.pt`) 99 Freya cümlesinde %12,2 WER ve 0,925 ses benzerliği ölçtü. Ön eğitimli model %3,8 WER, gerçek okumalarım 0,938 benzerlik ([ölçümler](https://github.com/0xyene/yz50/tree/main/demo-day)).

| Notebook | Ne yapar |
|---|---|
| `v2_1_finetune_clean.ipynb` | v1 ile aynı fine-tune, ama gürültülü video sesi olmadan (yalnız temiz okumalar). Her 100 adımda checkpoint. |
| `v2_2_blend_eval.ipynb` | Fine-tune ağırlıklarını ön eğitimle karıştırır (eğitimsiz), adayları ölçer, kazananı seçimde kullanılmayan 396 cümlede v1 ile karşılaştırır. |

Colab'da (GPU) çalışır, verileri Drive'daki `yz50-demo-day/` klasöründen okur. `v2_2` tek başına da çalışır: eksik checkpoint'leri atlar.
Kazanan `ckpt/tts_v2_*.pt` olarak kaydedilir. Hugging Face'e yükleme kapalı gelir (`UPLOAD = False`), açılınca da var olan dosyanın üstüne yazmaz.

Uygulamada denemek: `CKPT_PATH=/yol/tts_v2_….pt streamlit run streamlit_app.py`

Notebook'lar `train/src/*.py` dosyalarından üretilir: `python train/build.py`. Model ve sözlük, uygulamayla ortak (`src/`).

## Komut satırından

`python train/run.py NOTEBOOK --root KLASÖR AYAR=DEĞER ...` bir notebook'u Drive bağlamadan, ayarları dışarıdan değiştirerek çalıştırır.
`bash train/finetune_distill.sh KLASÖR` üretilen ses verisini (`tokens/me_distill`) sınar: iki fine-tune'un tek farkı bu veri; ikisi de v1 ile aynı cümlelerde ölçülür.
