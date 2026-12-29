# Data Engine v2 & Post-Training Playbook (`yz50-tts` v4)

> Concrete execution plan for turning `yz50-tts` v4 into a **natural, human-sounding Turkish TTS model in Alperen's voice** — grounded in real local Stage-1 measurements, competitor ablations (`Alania-2`, `Antalia-1`, `Antalia-2 Mini`, `FreyaTTS`), and strict Colab GPU cost discipline (`GEMINI.md`).

---

## 1. Stage-1 Diagnostic Audit (Real Measurements, Zero Guesswork)

Source: `/Users/alperensu/yz50-tts-runs/v4_stage1/results_v4.json` (99-sentence `pick` split of `freyavoice/freya-tr-eval`, faster-whisper `large-v3` after 8 kHz round-trip, UTMOS, pause/pace from `exp/naturalness.py`). Re-run anytime via `python3 exp/audit_stage1_and_data.py`.

**Real Alperen Target Profile:** `17.7 cps` (full 15.5 min read corpus) · `~1.00 pause/sent` · `pitch_sd = 3.16 st` · `11-band timbre_z = 1.16`

| Run | Feat | Params | WER | CER | UTMOS | Pauses | CPS (Δ vs Alperen) | Mean Len | `val_flow` | `gap_flow` | RTF | Train Min |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f5_mas_shortcut` | `audiovae2` | 39.2M | **1.3%** | **0.2%** | 2.50 | **0.64** | 19.8 (+2.1) | 3.22s | 0.7259 | +0.0096 | **0.008** | 20 |
| `dual_ar_mimi16` | `mimi16` | 43.8M | 1.7% | 0.3% | 2.79 | 0.37 | 20.0 (+2.3) | 3.10s | 4.77\* | +0.1655\* | 0.075 | 19 |
| `ar_dual_cfg_r4` | `mel` | 39.2M | 2.2% | 0.4% | **3.57** | 0.22 | 21.7 (+4.0) | 2.83s | **0.1778** | **+0.0019** | 0.353 | 40 |
| `ar_vae2_frontier` | `audiovae2` | 39.5M | 10.4% | 8.3% | 3.17 | 0.34 | 26.3 (+8.6) | 3.57s | 0.6890 | +0.0206 | 0.152 | 61 |
| `f5_flow` | `mel` | 38.6M | 35.7% | 14.0% | 3.52 | **0.77** | **18.1 (+0.4)** | 3.39s | 0.1867 | -0.0097 | 0.010 | 21 |

*\*Token cross-entropy `val_loss` / `gap_loss` for discrete `dual_ar_mimi16`.*

### Three Critical Root Causes Exposed by Stage-1

1. **Why `ar_vae2_frontier` hit 10.4% WER, 8.3% CER, and 26.3 cps:**
   - **Patch granularity × unscaled `stop_pos_weight`:** At 25 Hz AudioVAE2 with `patch=2`, each AR step is **80 ms** (`12.5 Hz`, `1.88×` fewer patches per utterance than 93.75 Hz Mel with `patch=4` = 42.7 ms). Keeping `stop_pos_weight=10.0` nearly doubled positive stop-head pressure (`val_stop=0.0429` vs `ar_dual_cfg_r4`'s `0.0330`). Result: bimodal stop-head failure — premature cutoffs spiked `pick25_cps` to **38.3 cps** at step 2666 (finishing at `26.3 cps` and `8.3% CER`), while missed stops stretched other clips (`mean_len_s=3.57s` vs `2.83s`).
   - **Shortcut + latent noise interference:** Enabling `--shortcut` (`SC_SHARE=0.25`, 8-step Euler) + `input_noise=0.05` from step 0 on higher-variance 64-dim VAE latents (`val_flow=0.6890`) diverted 25% of flow steps to self-consistency and drove the highest flow overfitting (`gap_flow=+0.0206` at 5,333 steps).
   - **Action:** Scale `stop_pos_weight` down (`4.0–5.0`) or test `patch=1` (40 ms, 25 Hz); train pure flow matching first (`shortcut=False`) and distill shortcut only in a short cooldown.

2. **Why `f5_mas_shortcut` hit 1.3% WER, 0.64 pauses, 0.008 RTF — yet only 2.50 UTMOS:**
   - **MAS was a massive breakthrough:** Adding `--use_mas` crushed NAR WER **28×** (`35.7% → 1.3%`) while preserving natural pacing (`0.64` pauses, `19.8 cps`) at **44× faster inference** than `ar_dual_cfg_r4` (`0.008` vs `0.353 RTF`).
   - **UTMOS 2.50 is NOT an F5 or AudioVAE2 ceiling:** `f5_flow` (Mel, no shortcut) hit **3.52 UTMOS**, and `ar_vae2_frontier` on the *exact same* frozen AudioVAE2 decoder hit **3.17 UTMOS** (`+0.67` higher) simply by achieving lower `val_flow` (`0.6890` vs `0.7259`) and lower `val_sc` (`0.00236` vs `0.00348`).
   - **Exact failure curve:** `f5_mas_shortcut` peaked on `pick25_utmos` at **step 2000 (`2.76`)**, then **regressed** (`2.66 → 2.58 → 2.50`) as `val_sc` climbed (`0.00308 → 0.00409`). Under-converged 64-dim latent flow (`val_flow=0.7259`, `flow_repeats=1`, `4k` steps) + 8-step equal Euler (`sway=0.0`) leaves residual latent noise that the 48 kHz AudioVAE2 decoder amplifies into audible roughness/clipping (`peak=0.99`).
   - **Action:** Train `f5_mas` with **pure flow matching first** (`shortcut=False`, 16–32 Euler steps + sway `-0.8`, larger DiT + longer schedule), then distill shortcut in a separate late stage.

3. **Why `ar_dual_cfg_r4` hit 3.57 UTMOS & 2.2% WER — yet only 0.22 pauses & 21.7 cps:**
   - **The 100% synthetic Alania pacing ceiling:** Trained with `real_frac=0%` on 68.8 h of Alania synthetic speech, it converged cleanly (`val_flow=0.1778`, `gap_flow=+0.0019`), locking into Alania's breathless synthetic rhythm (`pick25_pauses` flat at `0.16 → 0.12 → 0.28 → 0.24`, final `0.22` — a **4.5× deficit** vs Alperen's `~1.00`, and **+22.8% faster** than `17.7 cps`).
   - **Confirmed by local `nat/run1` audit:** Unstretched VoxCPM2 clones dropped pauses `1.00 → 0.25` (`24.23 cps`); WSOLA-slowed clones destroyed pauses entirely (`0.00`); raising CFG `1.0 → 2.5` crushed pauses `0.56 → 0.19`.
   - **The Naturalness-First Rule:** Natural conversational Turkish models (e.g. Freya Adam V1) sit around **~5% WER**, NOT 1% WER. Chasing 0–1% WER on 100% synthetic data yields stiff, robotic cadence. Every data gate, Best-of-K ranker, and RL reward in v4 therefore treats WER as a **flat pass/fail gate (`<= 6%`)** and optimizes **11-band `timbre_z`, natural pausing, pace match, pitch dynamics, and human preference**.

---

## 2. Data Mixture Recipe (60% Synthetic Alania + 40% Filtered Real Expressive)

All sources below are open-licensed (strictly obeying `GEMINI.md` Rule #5 — no undeclared-license scraping enabled by default) and cached via `pipeline/sources_v2.py` using `src/tr_normalize.py` (deterministic Turkish text normalizer with dotted/dotless `İ/i/I/ı`, times, dates, currency, acronyms, and vowel-harmony suffix re-attachment).

| Mix Share | Source Key | Hugging Face Dataset | License | Scale | Filtering & Conditioning Tags |
| ---: | --- | --- | --- | --- | --- |
| **60%** | `alania_synth` | `cloud0day3/alania-synthetic-speech-tr` | CC-BY-4.0 / CC-BY-SA | 3,411 h (shard-selectable) | Clean acoustic/pronunciation backbone; `duration <= 16s`, `text_spoken` normalized. |
| **18%** | `alania_captions` | `cloud0day3/alania-speech-captions-tr` + `espnet/yodas3` | CC-BY-4.0 / CC-BY-3.0 | 2,398 h raw | `bandwidth >= 16000`, clean/low-noise, **mandatory TTS-contamination filter**, extract `<studio>`/`<wild>`, pace/pause/pitch style tags. |
| **10%** | `freya_yodas` | `freyavoice/yz50-yodas-tr-1000h` | CC-BY-4.0 | 1,000 h | **Mandatory TTS-contamination filter**, SNR `>= 20 dB`, natural conversational phrasing. |
| **5%** | `emotional_tr` | `atasoglu/turkish-emotional-speech-100h` | Apache-2.0 | 100 h (48 kHz) | Preserve 8 emotions + 4 styles (`normal`, `whisper`, `laughter`, `sigh`) for prosody range. |
| **4%** | `tsc_clean` | `KaanAydinli/tsc-tr-filtered-94h-clean` | MIT | 94 h | Clean multi-speaker real Turkish speech. |
| **3%** | `antalia_voice` | `cloud0day3/antalia-voice-corpus` | CC-BY-4.0 | 5.008 h (48 kHz) | Highest-quality real studio natural-pause monologues & dialogue (upsampled slightly in mid-training). |

### Mandatory Data Hygiene Gates (Enforced in `pipeline/sources_v2.py`)
1. **TTS-Contamination Filter (`cloud0day3/tts-contamination-detector`):** Mandatory on all YODAS-derived sources (`alania_captions`, `freya_yodas`) — removes the ~20% secretly AI-generated YouTube TTS clips that poison real-speech prosody.
2. **Benchmark `LeakCheck` v2:** Blocks exact matches AND shared 5-word runs against **ALL THREE** held-out sets:
   - `freyavoice/freya-tr-eval` (495 sentences)
   - `cloud0day3/antalia-eval` (120 prompts)
   - `me_read/val` (Alperen's held-out recordings)
3. **Naturalness-Preserving Audio Prep:** Edge-only silence trimming keeping **60–100 ms** natural onset/offset breath; **NEVER strip internal pauses** and **NEVER apply WSOLA**. Store per-clip metadata (`pause_count`, `pause_s`, `chars_per_s`, `snr_db`, `bw_hz`, `source`, `style_tags`, `licence`).
4. **Drive Caching Rule (`GEMINI.md`):** Always save encoded AudioVAE2 latent shards (`cache_v4_audiovae2`) directly to Google Drive so Colab disconnects never re-burn GPU units on feature extraction.

---

## 3. Alperen Voice Acquisition & Distillation v2

Before voice post-training, upgrade Alperen's voice pool from the old 15.5 min read-only clips + flat/WSOLA clones:

1. **Record 45–60 min of natural conversational speech (0 GPU units, huge ROI):**
   - Follow `docs/ALPEREN_RECORDING_GUIDE.md` (generated/verified leak-free by `pipeline/recording_script_alperen.py`) in **ONE consistent mic/room/distance**:
     * 40 unscripted conversational monologue prompts (real pauses, breaths, natural pitch)
     * 60 multi-clause conversational sentences (commas, `...`, questions, exclamations, **`ö`-initial words**)
     * 50 short 1–3 word replies (`"Tamam"`, `"Bir dakika"`, `"Aynen ya"`, `"Ciddi misin?"`)
     * 30 numbers/times/dates/acronyms/foreign-word sentences
2. **VoxCPM2 Rank-32 LoRA (`--prep_lora` in `pipeline/distill_v2.py`):**
   - Train a rank-32 LoRA for **200–400 steps** on Alperen's clean recordings (48 kHz out; **L4 GPU**, ~8–15 min). Beats zero-shot cloning massively on natural pausing and spectral color.
3. **Distillation v2 (`pipeline/distill_v2.py`):**
   - Stratified prompts from `cloud0day3/alania-domain-text-tr` (multi-clause narrative, questions, dialogue, numbers, short replies) gated by `LeakCheck` v2.
   - **Hard gates on every take:**
     * `clip_start_ok(ref, hyp)` — specifically catches VoxCPM2's 74% `ö`-initial phantom-syllable bug (`önce → latte`) that slips past whole-line CER.
     * `timbre_z <= 1.35` against Alperen's real 11-band profile (`exp/timbre.py`).
     * Natural pace band `14.0–19.8 chars/s`, no dead pause `> 1.0s`, and `>= 1` internal pause on multi-clause prompts (`>= 70` chars with `, ; — ...`). **Zero WSOLA.**
   - **Best-of-3 Naturalness-First ranking:** Flat inside `WER <= 6%` / `CER <= 3%`, ranking passing takes by `timbre_z`, WavLM sim, pause/pace match to real Alperen, and UTMOS.
4. **MMS Short-Utterance Mining (`pipeline/short_utterances.py`):**
   - Runs `torchaudio.pipelines.MMS_FA` with Turkish→ASCII romanization over Alperen's real + distilled clips to slice clean **1–3 word spans (`0.35s–1.60s`)** with 60 ms natural fade/context padding for Stage 3.

---

## 4. Step-by-Step Post-Training Sequence (`exp/posttrain_v4.py`)

Run these stages sequentially on **L4 (24 GB)** starting from the best Stage-2 base checkpoint (AudioVAE2 continuous flow model: `F5AlignedFlowTTS` w/ MAS or `ARFlowTTS` w/ fixed `stop_pos_weight`). Every stage saves resumable EMA + optimizer checkpoints to Drive.

| Stage | Goal | Key Recipe & Guardrails | Typical Steps / LR |
| --- | --- | --- | --- |
| **Stage 1: Expressive Anneal** (`anneal`) | Shift base model toward rich, natural pauses & 48 kHz studio prosody before locking speaker. | Clean real expressive latents (`antalia_voice` + clean `alania_captions` + `emotional_tr`), cosine/WSD cooldown from EMA weights. | 1,000–2,000 steps · `1e-4 → 1e-5` |
| **Stage 2: Consistency Voice-Lock SFT** (`voice_lock`) | Lock Alperen's exact 11-band timbre (`timbre_z <= 1.25`) & cadence WITHOUT forgetting Turkish or collapsing F0. | Init from **EMA weights**; **45% foundation replay** + **55% target voice** (real upsampled + LoRA-distilled); **velocity-preservation MSE (`w_vel=0.5`)** against frozen EMA reference on replay batches; optional rank-32 `ZeroInitLoRALinear` (bit-exact at init `atol=1e-5`); **`AutoAbortMonitor`** rolls back immediately on val/CER/timbre regression. | 800–1,500 steps · `5e-5` |
| **Stage 3: MMS Short-Utterance SFT** (`short_sft`) | Eliminate 1–3 word phrase collapse, cutoff, or hallucination loops. | **50/50 mix** of MMS-mined short clips (`0.35–1.6s`) + full Alperen sentences, low LR continuation from Stage-2 EMA. | 500–1,000 steps · `5e-5` |
| **Stage 4A: Iterative RFT** (`rft`) | Pull sampling distribution toward Alperen's most natural takes (higher pause/pace/timbre match). | Generate Best-of-N (`N=6–8`) rollouts; score with `exp/reward.py` (hard gate `WER <= 6%`, **zero bonus for lower WER inside band**, ranks on `timbre_z`, `wavlm_sim`, `pace_err`, `pitch_err`, `pause_match`, `utmos`); SFT on top-1 winners beating group median by margin, mixed with replay + `w_vel=0.5`. | 300–600 steps · `3e-5` |
| **Stage 4B: DiffusionNFT / Flow-DPO + Micro Human A/B** (`nft` / `dpo`) | Directly push flow velocity field toward human-preferred natural takes (`y+`) and away from robotic/rushed/off-timbre takes (`y-`). | 1. Generate 30–50 blind pairs via `exp/pref_studio.py` (`--manifest rollouts.jsonl`).<br>2. Alperen listens & labels in dark-mode HTML (~5 min, keys `1/2/3`, `A/B`, `N/P`, tags) → exports un-blinded `preferences.jsonl`.<br>3. Fit calibrated `RewardWeights` via Bradley-Terry (`exp/reward.py`) + summarize Elo (`exp/pref_studio.py --summarize preferences.jsonl`).<br>4. Run **DiffusionNFT** (implicit `v_pos`/`v_neg` velocity update w/ `v_ref` KL reg, no ODE backprop) or **Flow-DPO** (shared-`t`/shared-`eps` MSE contrast vs frozen `v_ref`). | 200–400 steps · `2e-5` · `beta=0.1–0.5` |

> **Final Held-Out Check (`GEMINI.md` Rule #6):** Use `pick` (99) / `pick25` for every intermediate stage decision. Only run `--split held --allow_held` (396 held-out Freya sentences) and `cloud0day3/antalia-eval` (120 prompts) **once** at the end for final reporting, and upload weights to Hugging Face under a **new filename** (Rule #2).

---

## 5. Colab GPU Cost & Budget Table (Strict `GEMINI.md` Compliance)

**Measured Colab Rates (`GEMINI.md`, 2026-12-28):**
- **NVIDIA L4 (24 GB):** **`2.73 units/hr`** — **DEFAULT** for all data prep, AudioVAE2 encoding, VoxCPM2 LoRA, distillation, small/medium (`39M–100M`) screening, and ALL post-training stages!
- **NVIDIA A100-80GB (80 GB):** **`13.10 units/hr`** (`4.8×` L4 cost, only `~1.7×` faster on small models = `~2.6×` worse units/run!) — **STRICTLY RESERVED for `280M+` Stage-2 base pretraining** that actually saturates >24 GB VRAM and Tensor Cores.

| Phase | Stage (`run_v4_data_and_posttrain.sh`) | Recommended GPU | Est. Wall Time | Rate (units/hr) | Est. Colab Units | Drive Cache / Artifact |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 0. Data & AudioVAE2 Cache (~150–300h mix) | `data_cache` | **L4 (24 GB)** | 1.5–3.0 h | 2.73 | **4.1–8.2** | `Drive/.../cache_v4_audiovae2/` |
| 1. VoxCPM2 Rank-32 LoRA (Alperen) | `voxcpm_lora` | **L4 (24 GB)** | 0.25 h | 2.73 | **0.7** | `Drive/.../alperen_lora/` |
| 2. Distillation v2 (Best-of-3, ~1–2h kept) | `distill_v2` | **L4 (24 GB)** | 1.0–2.0 h | 2.73 | **2.7–5.5** | `Drive/.../me_distill_v2/` |
| 3. MMS Short-Utterance Mining | `mine_short` | **L4 / CPU** | 0.15 h | 0.0–2.73 | **0.0–0.4** | `Drive/.../me_short_mms/` |
| 4. Stage-1 Screening Follow-up (`39M`, e.g. `f5_mas` pure FM) | `run_v4_stage1.sh` | **L4 (24 GB)** | 0.6 h / run | 2.73 | **1.6 / run** | `Drive/.../v4_stage1/` |
| 5. Stage-2 Base Pretrain (`280M+`, 60/40 mix) | *(separate Stage-2 run)* | **A100-80GB** | 4.0–6.0 h | 13.10 | **52.4–78.6** | `Drive/.../v4_stage2/` |
| 6. Post-Train Stage 1: Expressive Anneal | `anneal` | **L4 (24 GB)** | 0.5–0.8 h | 2.73 | **1.4–2.2** | `Drive/.../v4_posttrain/anneal/` |
| 7. Post-Train Stage 2: Voice-Lock SFT | `voice_lock` | **L4 (24 GB)** | 0.4–0.7 h | 2.73 | **1.1–1.9** | `Drive/.../v4_posttrain/voice_lock/` |
| 8. Post-Train Stage 3: Short-Utterance SFT | `short_sft` | **L4 (24 GB)** | 0.25–0.4 h | 2.73 | **0.7–1.1** | `Drive/.../v4_posttrain/short_sft/` |
| 9. Post-Train Stage 4A: Iterative RFT | `rft` | **L4 (24 GB)** | 0.5–0.8 h | 2.73 | **1.4–2.2** | `Drive/.../v4_posttrain/rft/` |
| 10. Micro Human A/B + BT Calibration | `pref_studio.py` | **Local Mac** | 0.1 h | 0.00 | **0.0** | `preferences.jsonl` |
| 11. Post-Train Stage 4B: DiffusionNFT / Flow-DPO | `nft` / `dpo` | **L4 (24 GB)** | 0.3–0.6 h | 2.73 | **0.8–1.6** | `Drive/.../v4_posttrain/{nft,dpo}/` |
| **Total Data + Voice + Full Post-Training (excl. 280M Pretrain)** | — | **All on L4** | **~5–9 h** | **2.73** | **~14–25 units** | Resumable on Drive |

### Mandatory Colab Ops Checklist (Before Hitting Run)
- [ ] **Agree spend with Alperen** before launching any long/A100 run (`GEMINI.md` Rule #4).
- [ ] **Colab Pro (`subTier=1`) offline rule:** Standard Colab Pro disconnects ~30–40 min after laptop sleep/offline. Keep Mac plugged in and run **`caffeinate -dimsu`** in a local terminal during unattended runs.
- [ ] **Mount Google Drive first** (`/content/drive/MyDrive/yz50-demo-day`) and point `CACHE` + `OUT` to Drive so feature caches (`cache_v4_audiovae2`) and checkpoints survive disconnects.
- [ ] **Enable automatic teardown:** Pass `AUTO_UNASSIGN=1` to `exp/run_v4_data_and_posttrain.sh` so Colab calls `google.colab.runtime.unassign()` on exit (even on failure!).
- [ ] **Check *Manage sessions*** whenever switching between L4 and A100 so idle runtimes never silently burn units.

---

## 6. Turnkey Orchestrator Quickstart

Dry-run any stage locally (prints exact commands without GPU or network):
```bash
DRY_RUN=1 bash exp/run_v4_data_and_posttrain.sh data_cache voxcpm_lora distill_v2 mine_short
DRY_RUN=1 bash exp/run_v4_data_and_posttrain.sh anneal voice_lock short_sft rft nft dpo
```

Run on Colab L4 with automatic `runtime.unassign()` at exit:
```bash
!AUTO_UNASSIGN=1 bash /content/repo/exp/run_v4_data_and_posttrain.sh data_cache
!AUTO_UNASSIGN=1 BASE_CKPT=/content/drive/MyDrive/yz50-demo-day/experiments/v4_stage2/base.pt \
    bash /content/repo/exp/run_v4_data_and_posttrain.sh anneal voice_lock short_sft
```

Run the Micro Human A/B loop locally after generating rollouts:
```bash
python3 exp/pref_studio.py --manifest runs/rft_rollouts.jsonl --out runs/pref_round1.html
# Open runs/pref_round1.html in browser -> rate 30-50 pairs -> Export preferences.jsonl
python3 exp/pref_studio.py --summarize runs/preferences.jsonl
```
