# YZ50 Sıfırdan Türkçe TTS (99M)

Sıfırdan yazılmış GPT-2 mimarisi (12 katman, 768 boyut). Türkçe konuşmada ön eğitim, sonra kendi ses kayıtlarımla ince ayar (adım 1500).
Metin → Mimi codec token'ları ([kyutai/mimi](https://huggingface.co/kyutai/mimi)) → 24 kHz ses. Bu ses yapaydır.

**Dene: https://yz50-tts.streamlit.app** (CPU'da çalışır, kısa bir cümle ~10 sn).

Bu repo modelin Streamlit arayüzü. Ağırlıklar Hugging Face'ten iner: [oxyene/yz50-tts](https://huggingface.co/oxyene/yz50-tts).

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## v1 ve v3'ü yan yana dene (yerel)

```bash
python3 compare.py
```

Mac'te `Sesleri dene.command` dosyasına çift tıklamak da olur. `requirements.txt`'teki torch, transformers, numpy ve huggingface_hub yeter, Streamlit gerekmez.
Model dosyaları `~/yz50-tts-runs/ckpt` içinde aranır (`CKPT_DIR` ile değişir), yoksa Hugging Face'ten iner.

- Demo Day sayfası: https://0xyene.github.io/yz50/demo-day/page/
- Eğitim kodu: https://github.com/0xyene/yz50/tree/main/demo-day
- Lisans: MIT
