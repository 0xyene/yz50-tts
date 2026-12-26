# Lab results (exp/lab.py)

35M-class models, 71 h of Alania, 6,000 steps unless noted, one A100. WER/CER: 100 Freya-TR-Eval sentences, faster-whisper large-v3, 8 kHz round trip. Val: bits per second of audio on held-out Alania (lower is better; cb4 covers 4 codebooks only, not comparable).

Full write-up: https://claude.ai/artifact/LNHw8AEs4zSPkYMDTt3Z7C

| variant | params | val bits/s | steps | train min | WER | CER | UTMOS | WER guided 2.0 |
|---|---|---|---|---|---|---|---|---|
| best_3x | 33.4M | 526 | 18000 | 46.7 | 5.3% | 1.4% | 3.10 | 4.5% |
| best | 33.4M | 547 | 6000 | 15.6 | 5.9% | 1.7% | 2.84 | 2.8% |
| muon | 34.7M | 560 | 6000 | 9.6 | 10.3% | 3.8% | 2.84 |  |
| modern_cfg | 33.4M | 575 | 6000 | 14.0 | 12.0% | 3.8% | 2.77 | 6.0% |
| modern | 33.4M | 575 | 6000 | 14.0 | 10.8% | 3.5% | 2.80 |  |
| twice | 34.7M | 582 | 6000 | 15.4 | 11.8% | 3.9% | 2.84 |  |
| rope | 33.7M | 582 | 6000 | 10.3 | 11.6% | 4.1% | 2.79 |  |
| best_frame | 43.0M | 587 | 6000 | 9.3 | 9.0% | 2.6% | 2.77 |  |
| modern_cfg_repeat2 | 20.9M | 587 | 6000 | 14.1 | 13.4% | 4.7% | 2.75 | 5.9% |
| cfg | 34.7M | 587 | 6000 | 8.6 | 14.5% | 4.8% | 2.74 | 4.8% |
| deep | 35.5M | 589 | 6000 | 11.6 | 13.8% | 4.7% | 2.79 |  |
| cbloss | 34.7M | 594 | 6000 | 8.6 | 15.4% | 5.8% | 2.78 |  |
| rmsnorm | 34.7M | 594 | 6000 | 8.5 | 16.0% | 6.4% | 2.76 |  |
| docmask | 34.7M | 595 | 6000 | 14.0 | 17.6% | 6.9% | 2.75 |  |
| base | 34.7M | 597 | 6000 | 8.6 | 19.8% | 7.6% | 2.75 |  |
| repeat2 | 22.1M | 597 | 6000 | 8.6 | 14.6% | 5.6% | 2.78 |  |
| relu2 | 34.7M | 600 | 6000 | 11.1 | 20.5% | 8.0% | 2.76 |  |
| loop_mid | 22.1M | 600 | 6000 | 8.6 | 29.8% | 12.7% | 2.76 |  |
| swiglu | 34.5M | 606 | 6000 | 9.4 | 29.4% | 12.5% | 2.75 |  |
| cb0x3 | 34.7M | 606 | 6000 | 8.5 | 21.0% | 7.4% | 2.72 |  |
| qknorm | 34.7M | 608 | 6000 | 10.8 | 76.6% | 39.8% | 2.73 |  |
| loop | 15.8M | 617 | 6000 | 8.6 | 29.4% | 13.2% | 2.74 |  |
| wide | 36.9M | 621 | 6000 | 7.2 | 76.7% | 38.0% | 2.69 |  |
| frame_depth_modern | 43.0M | 627 | 6000 | 4.8 | 16.6% | 5.5% | 2.70 |  |
| frame_depth_rope | 43.3M | 654 | 6000 | 4.3 | 83.9% | 43.4% | 2.68 |  |
| frame_depth | 43.5M | 694 | 6000 | 3.5 | 111.0% | 81.5% | 2.61 |  |
| frame_delay_rope | 42.1M | 724 | 6000 | 3.3 | 43.9% | 20.7% | 2.29 |  |
| frame_par | 42.3M | 762 | 6000 | 2.6 | 98.5% | 63.3% | 1.74 |  |
| frame_delay | 42.3M | 765 | 6000 | 2.6 | 101.1% | 68.5% | 2.22 |  |
| data_5 | 34.7M | 816 | 6000 | 8.6 | 59.2% | 29.4% | 2.59 |  |
| data_1 | 34.7M | 2134 | 6000 | 8.6 | 110.1% | 86.4% | 2.46 |  |
| cb4 | 30.5M | 252 | 6000 | 7.7 | 19.9% | 7.0% | 2.73 |  |
| loop_wide | 44.2M | 609 | 6000 | 18.6 | (scoring ran out of GPU memory) | | | |

## Real (ISSAI) vs synthetic (Alania) pretraining data

ISSAI Turkish speech corpus, filtered by `pipeline.scrape`: about 135 h kept of 218 h (61%); most rejects had background noise or music.
Same small `best` recipe (33M, 6,000 steps), Freya sentences, 100 sentences, seed 0, scored together on one L4.

| Variant | Data | Val bits/s (Alania val) | WER plain | WER guided (2.0) | CER guided | UTMOS |
| --- | --- | --- | --- | --- | --- | --- |
| best | 71 h Alania (synthetic, 2 voices) | 547 | 6.4% | **2.6%** | 0.6% | 2.87 |
| best_mix | 35 h Alania + ~31 h ISSAI | 565 | **5.3%** | 3.5% | 1.0% | 2.83 |
| best_real | ~63 h ISSAI (real, many speakers) | 765 | 30.4% | 12.0% | 5.1% | 2.43 |

Real speech alone is far worse at this size and step budget: many speakers, rooms and microphones are a harder distribution for a 33M model in 6k steps.
A half-and-half mix nearly matches clean synthetic data and is slightly better without guidance, but synthetic still wins with guidance.
Real data is not the next lever at this scale; it may pay off in a bigger, longer run, or as a minority share for robustness.
