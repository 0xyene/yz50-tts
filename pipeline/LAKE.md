# Turkish speech data lake

Every Turkish speech set we use or could use, in one place. Token folders live in Drive `yz50-demo-day/tokens/<folder>`,
all in the same format (`train_*.npz` + one `.jsonl` line per clip). New clips also record `pauses` (pauses of 150 ms or
more inside the clip, counted like `exp/naturalness.py`), so a training run can choose clips that pause like people do.

Pauses per sentence below were all measured with the same `pace()` on up to 40 clips per set (survey, 29 Dec 2026).
For comparison: Alperen's readings 1.0, v3 0.4, the voice clones in training 0.25.

## In use

| Folder | What | Real? | Hours | Voices | Licence | Pauses / sentence |
|---|---|---|---|---|---|---|
| `alania` | Alania files 0-100: service dialogue and prose | synthetic (VoxCPM2) | 356 | 2,700 | CC BY 4.0 | about 0.7 per clip, 47% of clips none |
| `real_issai` | ISSAI Turkish Speech Corpus: read and broadcast | real | up to 218 | many | MIT | about 1.0 (no punctuation) |
| `me_read` | Alperen's own readings | real | 0.26 | 1 | own | 1.0 |
| `me_distill`, `me_distill_slow` | VoxCPM2 clones of Alperen, normal and slowed | synthetic | 7.7 | 1 | own (teacher Apache-2.0) | 0.25 |
| (streamed by `exp/lab_v4_codec.py`) | Antalia voice corpus: one consented voice actor, studio, voice-agent dialogue | real | 5.0 | 1 | CC BY 4.0 | 2.8 (slow, 13.5 characters/s) |

## Ready to make: `bash pipeline/gpu_data.sh OUT`

| Folder | What | Real? | Hours | Voices | Licence | Pauses / sentence |
|---|---|---|---|---|---|---|
| `real_yodas3` | Turkish YouTube (talks, news, lectures, vlogs), segments chosen by PatientDesk's measurements: DNSMOS 3.2+, SNR 25 dB+, band 15 kHz+, no reverb, transcript agrees with YouTube's | real | 385 (`--tier wide`: 829) | 8,500 | CC BY (YODAS uploaders), captions CC BY 4.0 | 1.25 by their count; 1.2 by ours on 54 test clips |
| `emotional_tr` | 8 emotions, laughs, whispers, sighs | synthetic (Ahenk TTS, VoxCPM2) | 101 | 5 | Apache-2.0 | 0.9 |
| `omnivoice_tr` | conversational, hesitations, sighs; multi-sentence clips | synthetic (OmniVoice) | about 61 | many | CC BY 4.0 | 1.0 |
| `alania_more` | Alania files 101-654 | synthetic (VoxCPM2) | about 2,000 | 2,700 | CC BY 4.0 | as `alania`: select by `pauses` |

All four tested end to end on a CPU (download, checks, Mimi tokens): YODAS3 54 of 54 clips kept, emotional 28 of 28,
OmniVoice 12 of 14 (2 were over 16 s). Not run on a GPU yet. Listening samples: project files `data_lake/samples/`.

## Worth having later

- `tugrulbayrak/Real-TurnTurk`: 1-2 h of real two-person conversation, Apache-2.0, 1.9 pauses per sentence at 17.6 characters/s. Too small to train on; a good naturalness reference.
- `ysdede/khanacademy-turkish` (78 h of lectures) and `disco-eth/WorldSpeech` (1,008 h of parliament): real, pause-rich, non-commercial licences.
- `sarulab-speech/yodas2_sidon`: YODAS2 restored to 24 kHz, about 5,700 h, long recordings that would need cutting and transcripts.

## Not to use

- Benchmarks: Freya-TR-Eval, `RsGoksel/turkish-asr-benchmark-public`, FLEURS and MediaSpeech test splits. `LeakCheck` keeps Freya sentences out of every set.
- Real people's voices without shown consent: the `omersaidd` actor sets, the VoiceHub MOSS clones of them, `veripazari`/`afkfatih` combined sets, `falan42` (one YouTuber).
- Audiobook rips (`serdarcaglar`), sets with no licence (`yt-data-1` and `Aynursusuz` podcast merges), Azure TTS output (`erenfazlioglu`).
- Teachers that pause as little as our clones (survey of a public arena): OmniVoice 0.8, Chatterbox v3 0.6, Orkhon 0.5 pauses per sentence. Freya 2.8, antalia-mini 1.8, XTTS-v2 1.2 pause like people.

## Caveats

- Turkish YouTube can contain TTS voices; PatientDesk found 20% in English YouTube data. Nobody has measured Turkish.
- PatientDesk's YODAS3 terms: do not clone or imitate these speakers. They are pretraining voices only.
- Pretraining tests on 35M models: real speech alone (ISSAI) 12.0% word errors, half and half 3.5%, synthetic alone 2.6%. Mix real speech in as a share, don't replace.

Full survey (65 sets, per-set numbers): project files `data_lake/survey/SUMMARY.md`. Cloning tactics for pauses: `data_lake/pauses/RESULTS.md`.
