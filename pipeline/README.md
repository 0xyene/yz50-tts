# Data pipeline

Makes training data for the TTS in the token format that `train/` and `exp/lab.py` already read (`train_*.npz`: text + 8 Mimi codes per frame).

## Is data the limit?

| | Clean speech | What the logs show |
|---|---|---|
| Pretraining (Alania, made by VoxCPM2) | 356 h (100 files, about 3.6 h each) | At step 60,000: training loss 2.79, validation 3.27. Validation has been flat since about step 48,000. |
| Alperen's voice (`me_read`) | 15.5 min | Validation loss is best at step 200-300 (4.23), then rises to 4.62 while training loss falls to 2.91. Word errors go from 5.6% to 12.2%. |

So the voice fine-tune is the short side: v1 memorises 15 minutes. Pretraining has about 5,500 h of audio seen from 356 h, so each clip was heard about 15 times; more files should help there too, but less.

## 1. Distillation: more of Alperen's voice

```bash
pip install voxcpm faster-whisper
python -m pipeline.distill --me $D/tokens/me_read --out $D/tokens/me_distill_test --n 100     # listen to out/listen/*.wav first
python -m pipeline.distill --me $D/tokens/me_read --out $D/tokens/me_distill --n 8000
```

VoxCPM2 speaks new Turkish sentences with Alperen's recordings as the reference. A clip is kept only if Whisper reads back the same sentence (CER up to 5%) and the voice is about as close to Alperen as their own recordings are to each other. Freya-TR-Eval and the validation sentences are never used.
`--me` also takes the raw recordings (`metadata.jsonl`, `sentences.json`, wavs), which are better references than the Mimi copies in `me_read`.
If the voice gate rejects many clips, train a LoRA on the recordings first: `--prep_lora <VoxCPM2 folder> --out lora/`, then VoxCPM's `scripts/train_voxcpm_finetune.py`, then `--lora lora/ckpt/latest`.

**Speaking rate.** The clone talks about 16% faster than Alperen: median 20.5 characters per second over the 1,882 kept clips against 17.7 in their own recordings (silence trimmed), the same for all 6 references. `--speed 0.87` slows each clip down (WSOLA: same pitch and voice) before the checks. On 8 test sentences it gave 18.3 characters/s with the same word errors and voice similarity (0.965 against 0.962). Asking VoxCPM2 itself to speak slower, with "(slightly slower, calm tone)" before the text, only reached 19.4 and sometimes skipped words.
For the rest of the 8,000: `python -m pipeline.distill ... --n 8000 --speed 0.87 --after $D/tokens/me_distill --out $D/tokens/me_distill_slow` (needs `pip install audiotsm`). `--after` skips the 2,000 sentences already tried, so the two folders can be compared in training.

To train on it: `EXTRA = [(f'{ROOT}/tokens/me_read', 20), (f'{ROOT}/tokens/me_distill', 1)]` in `v2_1_finetune_clean`.

## 2. Scraping: real Turkish speech

`python -m pipeline.scrape --source ...`

| Source | What | Licence |
|---|---|---|
| `alania --shards 101 655` | the rest of the pretraining corpus (synthetic) | CC BY 4.0 |
| `issai` | Turkish Speech Corpus, 218 h, real | MIT |
| `yodas --shards 0 N` | Creative Commons YouTube speech with captions, real | CC BY 3.0 |
| `archive` | archive.org audio, including LibriVox | only open licences |
| `rss --feeds URL` | podcasts whose feed states an open licence | only open licences |
| `folder --path DIR --tag me` | your own recordings | yours |

Long recordings are cut at pauses and transcribed with Whisper. Clips are dropped for: other languages, unsure transcripts, disagreement with the captions, noise or music, two voices, low predicted quality, odd speaking rate, or a benchmark sentence.

Both scripts can be stopped and run again; they continue where they stopped. `rejected.jsonl` says why each clip was dropped.

On a GPU, `bash pipeline/gpu_data.sh OUT` makes both big sets in one go: ISSAI (218 h, real) to `OUT/real_issai`, then Alania files 101-654 (about 2,000 h) to `OUT/alania_more`. Decoding and checks run in parallel processes (`--workers`), Mimi on the GPU. On this 4-core CPU without a GPU, ISSAI went at 11 times real time, 78% kept (dropped: pitch between male and female 15%, noise 7%); one Alania file: 96% kept.

## 3. How much does the codec lose?

`python -m pipeline.codec_ceiling --wavs DIR --voice` sends clips through Mimi and scores what comes out. No model on 8 codebooks can beat its 8-codebook row.

| Clips | Judge | Changed characters, 8 / 16 codebooks | Voice similarity, 8 / 16 |
|---|---|---|---|
| 18 real YouTube clips | Whisper small | 14.0% / 5.8% | - |
| 24 of Alperen's recordings | Whisper large-v3-turbo | 3.4% / 1.0% | 0.967 / 0.985 |
| 20 cloned clips (VoxCPM2) | Whisper large-v3-turbo | 1.6% / 1.4% | 0.962 / 0.985 |

The weak judge made the loss look bigger than it is. 8 codebooks cost a little clarity and voice, far less than v1's jump from 5.6% to 12.2% word errors.

## What has been tested

Tests (no GPU, no downloads): `python -m pytest tests`.
Run on real data: YODAS2 download, cutting, Whisper small, the caption check, Mimi, shard files (2 videos, 12 of 37 clips kept; the rest had background noise or music). The archive.org search.
ISSAI and Alania: the first 40 clips of each. VoxCPM2 cloning: 100 sentences on a CPU with 48 of Alperen's recordings as reference: 96 kept, median voice similarity 0.964 (their real recordings: 0.971). At least 3 of the 4 rejected ones were number or spelling differences, not speech errors.
Not run yet: XTTS, LoRA, the quality model (UTMOS), archive.org and podcast audio downloads.
