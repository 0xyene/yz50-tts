# TTS project handoff

As of 27 December 2026. Numbers come from the project's own experiment logs; they were not re-measured for this file.

**In short:** a Turkish text-to-speech model written and trained from scratch, speaking in Alperen's voice. The public app still uses v1. v3 is finished and makes about four times fewer word errors, but it sounds slightly robotic because it barely pauses. Fixing that is the current work, and it is waiting on a listening test.

## Architecture

Text → characters → autoregressive transformer → Mimi audio codes → Mimi decoder → 24 kHz audio.

- Each 0.08 s audio frame is 8 codes, predicted one at a time: 100 steps per second of speech.
- One input is `[BOS, voice tag, characters, SEP, audio codes, EOS]`. The vocabulary (16,512) is in `src/common.py`.

| | v1 (public app) | v3 (best) |
|---|---|---|
| Size | 99M, 12 layers × 768 | 98M, 12 layers × 768 |
| Design | GPT-2 style | RoPE, SwiGLU, RMSNorm, QK-norm |
| Training | AdamW | Muon + AdamW, text hidden in 10% of samples |
| Generation | one pass per step | two passes per step (guidance 1.5) |
| Voice data | 15.5 min of real readings, plus noisier video audio | the same readings + 7,524 cloned clips (about 7.7 h) |

Both were pretrained on Alania, about 350 h of synthetic Turkish speech. The shipped v3 is a blend: 60% voice fine-tune (step 900), 40% pretrained weights.

## Tech stack

- **Model and training:** PyTorch, Hugging Face `transformers` (Mimi), Colab Pro GPUs, checkpoints on Google Drive.
- **Voice cloning:** VoxCPM2 as the teacher, using Alperen's recordings as reference.
- **Scoring:** Freya-TR-Eval sentences, faster-whisper large-v3 for word errors, WavLM for voice similarity.
- **App:** Streamlit on CPU, weights from Hugging Face.

## Where things are

| What | Where |
|---|---|
| Public app (v1) | `main` branch, https://yz50-tts.streamlit.app |
| All v2 and v3 work | `v2` branch |
| Side-by-side app (v1 and v3) | private repo `yz50-tts-compare`, https://yz50-tts-compare.streamlit.app |
| App inference | `tts.py`, `src/model_v3.py` |
| Experiments, v3 training and scoring | `exp/lab.py`, `exp/run_big.sh`, `exp/voice_lab.py`, `exp/run_voice_more.sh` |
| Cloning and speech collection | `pipeline/` (see its README) |
| Released weights | https://huggingface.co/oxyene/yz50-tts |
| Checkpoints and tokens | Drive `yz50-demo-day/`: `ckpt`, `tokens`, `experiments/{lab,big,voice3d}` |
| Results of all variants | `exp/RESULTS.md`, [full report](https://claude.ai/artifact/LNHw8AEs4zSPkYMDTt3Z7C) |

`train/` holds the older v2 notebooks. v3 does not use them.

Run both models locally with `python3 compare.py`. Add `V3_FAST=1` for the faster v3.

## Key decisions

- **`main` is off limits.** Work goes on `v2`. New weights get a new filename on Hugging Face; never overwrite `finetune_c_step01500.pt`.
- **Non-commercial project,** so training on output from non-commercial models is allowed.
- **Combine the winners.** In 33M to 35M test models, modern blocks, Muon and guidance together cut word errors from 19.8% to 2.8%. v3 is that recipe at full size.
- **Clone the voice for data.** 15 minutes of real speech made v1 memorise it. Clones are kept only if Whisper reads them back correctly and the voice matches.
- **Stay with synthetic pretraining.** Small models with guidance: 2.6% word errors on synthetic speech, 3.5% on a half mix, 12.0% on real speech (ISSAI) only.
- **Stay with 8 Mimi codebooks.** 16 would help slightly, but doubles the steps per second.
- **Side-by-side app in its own repo,** so `main` stays untouched.

## What's working

Scores on 396 held-out sentences:

| Model | Word errors | Voice similarity | Characters per second |
|---|---|---|---|
| v1 | 12.6% | 0.926 | not measured |
| v2 (`tts_v2_v2_distill_step01500_a85.pt`) | 6.5% | 0.918 | not measured |
| **v3** (`tts_v3_voice_distill_step00900_a0.6_cfg1.5.pt`) | **3.1%** | 0.919 | 20.3 (Alperen: 17.7) |

- **Fast v3** (8-bit weights, both passes in one batch) is 3.4 times faster on the Mac, with no measurable quality loss on 80 sentences. It is on in the side-by-side app, where a short example takes about 8.5 s. It is off by default on `v2`.
- **Cloning, training and scoring** save as they go and continue after a Colab cut.

## Open issues

1. **v3 sounds slightly robotic.** Alperen pauses about once per sentence, v3 0.4 times, and its training clones 0.25 times (the slowed ones never). None of the 8 settings tried fixed it.
2. **Mimi adds slight pitch jitter,** even to real recordings. No setting fixes that.
3. **The cloning checks don't look at pauses,** so more clones from the same setup would repeat issue 1.
4. **v3 still speaks about 15% faster than Alperen.**
5. **Fast v3 online was not checked with speech recognition.** Only its speed, volume and length were.
6. **Text limits:** 200 characters and 12 seconds per request. Clock times such as 14:30 may be misread; write them in words.
7. **Two copies of the v3 model code:** `src/model_v3.py` was copied from `exp/lab.py`. Change both together.

## Next steps

1. **Alperen: pick A, B or C** for each of the 6 sentences in `v3_dogallik.html` (project files). A is v3 today, B is the best of 6 takes, C adds pauses at commas and full stops.
2. **If B wins:** add best-of-6 from `exp/bestof.py` to the app. It costs about 6 times the generation work.
3. **If C wins:** add the clause pauses to the app as a stopgap. Then make a small batch of clones with natural pauses, add a pause check to `pipeline/distill.py`, and fine-tune v3 again. Agree the GPU cost with Alperen first.
4. **Then decide on the public app.** Moving it from v1 to v3 needs Alperen's explicit yes.
5. **Later, for speed (v4):** run the large model once per frame and let a small one fill in the 8 codes. This needs a new pretraining run.

**GPU budget:** 31.8 Colab units were left on 26 December, with nothing running. An A100 costs about 9.6 units an hour and a full pretrain takes about 3 hours, so one would use nearly all of it. After switching GPU, end the old runtime under Manage sessions, or it keeps billing.
