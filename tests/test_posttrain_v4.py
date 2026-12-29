"""Comprehensive CPU unit tests for exp/reward.py and exp/posttrain_v4.py.

Runs cleanly offline on CPU with tiny ARFlowTTS (AudioVAE2 dim=64 & Mel dim=100) and
F5AlignedFlowTTS configs under both:
  python3 -m unittest discover -s tests -p "test_posttrain_v4.py" -v
  pytest tests/test_posttrain_v4.py -v
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "exp")
if EXP not in sys.path:
    sys.path.insert(0, EXP)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import lab  # noqa: E402
import lab_v4_codec as L4  # noqa: E402
import posttrain_v4 as PT  # noqa: E402
import reward as R  # noqa: E402
import v4_models as V  # noqa: E402


def _make_synthetic_samples(
    n: int,
    *,
    dim: int = 64,
    min_frames: int = 8,
    max_frames: int = 16,
    speaker: int = lab.ME,
    seed: int = 0,
    shift: float = 0.0,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    texts = [
        "Merhaba, bugün hava çok güzel.",
        "Yarın sabah toplantımız var, unutma.",
        "Bu modeli sıfırdan eğittik.",
        "Türkçe konuşma sentezi doğal olmalı.",
        "Kısa bir mola verelim.",
        "Tamam.",
    ]
    out = []
    for i in range(n):
        t = texts[i % len(texts)]
        T = int(rng.integers(min_frames, max_frames + 1))
        feat = (rng.standard_normal((T, dim)).astype(np.float32) * 0.5) + shift
        out.append(dict(text=t, text_ids=np.array(lab.encode_text(t), dtype=np.int64), feat=feat, speaker=speaker, dur_s=T / 25.0))
    return out


def _make_pref_pairs(n: int, *, dim: int = 64, frames: int = 12, seed: int = 10) -> list[dict]:
    rng = np.random.default_rng(seed)
    texts = [
        "Merhaba, ben Alperen.",
        "Bugün güzel bir gün.",
        "Doğal duraklamalar çok önemli.",
        "Ses rengini korumak istiyoruz.",
    ]
    pairs = []
    for i in range(n):
        t = texts[i % len(texts)]
        t_ids = np.array(lab.encode_text(t), dtype=np.int64)
        # Distinct, clearly separable y+ (centered at +1.2) vs y- (centered at -1.2)
        pos_feat = (rng.standard_normal((frames, dim)).astype(np.float32) * 0.15) + 1.2
        neg_feat = (rng.standard_normal((frames, dim)).astype(np.float32) * 0.15) - 1.2
        pairs.append(dict(text=t, text_ids=t_ids, pos_feat=pos_feat, neg_feat=neg_feat, speaker=lab.ME))
    return pairs


def _write_npz_shard(path: str, samples: list[dict]) -> None:
    np.savez(
        path,
        feat=np.concatenate([s["feat"] for s in samples]).astype(np.float16),
        lens=np.array([len(s["feat"]) for s in samples], dtype=np.int32),
        text=np.concatenate([s["text_ids"] for s in samples]).astype(np.int16),
        text_lens=np.array([len(s["text_ids"]) for s in samples], dtype=np.int32),
        speaker=np.array([s["speaker"] for s in samples], dtype=np.int8),
    )


# ==================================================================== 1. Reward Tests
class TestNaturalnessReward(unittest.TestCase):
    def setUp(self):
        self.profile = R.TargetVoiceProfile()
        self.weights = R.RewardWeights()
        self.gate = R.HardGateConfig()

    def test_wer_flat_inside_passing_band_natural_beats_robotic(self):
        ref = "Merhaba, bugün size küçük bir projeden bahsetmek istiyorum."
        # Identical naturalness features, 4% WER vs 0% WER => EXACT same reward!
        base = dict(
            ref_text=ref,
            hyp_text=ref,
            cer=0.01,
            dur_s=3.2,
            max_pause_s=0.35,
            voiced=0.68,
            f0_med=130.0,
            timbre_z=1.15,
            wavlm_sim=0.88,
            cps=17.7,
            pitch_sd_st=3.16,
            pauses=1.0,
            utmos=3.6,
            aesthetics_ce=6.2,
            aesthetics_pq=6.5,
        )
        r_0pct = R.score_candidate({**base, "wer": 0.00}, self.profile, self.weights, self.gate)
        r_4pct = R.score_candidate({**base, "wer": 0.04}, self.profile, self.weights, self.gate)
        self.assertTrue(r_0pct.passed and r_4pct.passed)
        self.assertAlmostEqual(r_0pct.total_reward, r_4pct.total_reward, places=10)

        # Natural 4% WER clip ALWAYS beats robotic 0% WER clip!
        natural_4pct = R.score_candidate({**base, "wer": 0.04}, self.profile, self.weights, self.gate)
        robotic_0pct = R.score_candidate(
            {
                **base,
                "wer": 0.00,
                "cer": 0.00,
                "cps": 22.8,          # rushed synthetic pace
                "pitch_sd_st": 1.3,   # flat monotone pitch
                "pauses": 0.0,        # zero pauses
                "timbre_z": 2.1,      # spectral coloration drift
                "utmos": 3.5,
            },
            self.profile,
            self.weights,
            self.gate,
        )
        self.assertTrue(natural_4pct.passed and robotic_0pct.passed)
        self.assertGreater(natural_4pct.total_reward, robotic_0pct.total_reward + 1.0)

    def test_hard_gate_rejections(self):
        ref = "Yarın sabah saat dokuzda toplantımız var, unutma."
        good = dict(
            ref_text=ref,
            hyp_text=ref,
            wer=0.03,
            cer=0.015,
            dur_s=2.8,
            max_pause_s=0.35,
            voiced=0.66,
            f0_med=125.0,
            timbre_z=1.2,
            wavlm_sim=0.86,
            cps=17.5,
            pitch_sd_st=3.1,
            pauses=1.0,
            utmos=3.5,
        )
        ok = R.score_candidate(good, self.profile, self.weights, self.gate)
        self.assertTrue(ok.passed)
        self.assertEqual(ok.fail_reasons, [])

        # 1. WER > 6%
        r_wer = R.score_candidate({**good, "wer": 0.08}, self.profile, self.weights, self.gate)
        self.assertFalse(r_wer.passed)
        self.assertTrue(any("wer_exceeded" in x for x in r_wer.fail_reasons))
        self.assertLess(r_wer.total_reward, ok.total_reward - 5.0)

        # 2. CER > 3.5%
        r_cer = R.score_candidate({**good, "cer": 0.05}, self.profile, self.weights, self.gate)
        self.assertFalse(r_cer.passed)
        self.assertTrue(any("cer_exceeded" in x for x in r_cer.fail_reasons))

        # 3. `ö`-initial phantom syllable bug (both space-separated and joined!)
        for bad_hyp in ("ö yarın sabah saat dokuzda toplantımız var unutma", "öyarın sabah saat dokuzda toplantımız var unutma"):
            r_o = R.score_candidate({**good, "hyp_text": bad_hyp}, self.profile, self.weights, self.gate)
            self.assertFalse(r_o.passed, bad_hyp)
            self.assertTrue(any("clip_start" in x for x in r_o.fail_reasons), r_o.fail_reasons)

        # Legitimate `ö`-initial Turkish word must NOT false-fail!
        ok_o_ref = "Öğleden sonra görüşürüz."
        ok_o = R.score_candidate({**good, "ref_text": ok_o_ref, "hyp_text": ok_o_ref, "dur_s": 1.6}, self.profile, self.weights, self.gate)
        self.assertTrue(ok_o.passed, ok_o.fail_reasons)

        # 4. Dead pause > 1.0s
        r_pause = R.score_candidate({**good, "max_pause_s": 1.35}, self.profile, self.weights, self.gate)
        self.assertFalse(r_pause.passed)
        self.assertTrue(any("dead_pause" in x for x in r_pause.fail_reasons))

        # 5. Runaway duration (> 2.0 + 0.11 * n_chars)
        n_chars = len(R.normalize_tr_text(ref))
        r_runaway = R.score_candidate({**good, "dur_s": 2.0 + 0.11 * n_chars + 1.5}, self.profile, self.weights, self.gate)
        self.assertFalse(r_runaway.passed)
        self.assertTrue(any("runaway_duration" in x for x in r_runaway.fail_reasons))

        # 6. Empty audio
        r_empty = R.score_candidate({**good, "dur_s": 0.02}, self.profile, self.weights, self.gate)
        self.assertFalse(r_empty.passed)
        self.assertTrue(any("empty_or_short" in x for x in r_empty.fail_reasons))

        # 7. F0 outside speaker band (75-220 Hz) and low voiced
        r_f0 = R.score_candidate({**good, "f0_med": 310.0}, self.profile, self.weights, self.gate)
        self.assertFalse(r_f0.passed)
        self.assertTrue(any("f0_out_of_band" in x for x in r_f0.fail_reasons))

        r_unv = R.score_candidate({**good, "voiced": 0.12}, self.profile, self.weights, self.gate)
        self.assertFalse(r_unv.passed)
        self.assertTrue(any("low_voiced" in x for x in r_unv.fail_reasons))

    def test_preference_pair_builder_margins_and_contrasts(self):
        ref = "Merhaba, bugün hava çok güzel."
        grouped = {
            "p0": [
                dict(id="win_nat", ref_text=ref, hyp_text=ref, wer=0.04, cer=0.01, dur_s=2.0, max_pause_s=0.25,
                     voiced=0.68, f0_med=130.0, timbre_z=1.1, wavlm_sim=0.90, cps=17.7, pitch_sd_st=3.16, pauses=1.0, utmos=3.7),
                dict(id="close_tie", ref_text=ref, hyp_text=ref, wer=0.02, cer=0.01, dur_s=2.0, max_pause_s=0.25,
                     voiced=0.68, f0_med=130.0, timbre_z=1.12, wavlm_sim=0.89, cps=17.8, pitch_sd_st=3.14, pauses=1.0, utmos=3.68),
                dict(id="lose_robot", ref_text=ref, hyp_text=ref, wer=0.00, cer=0.00, dur_s=1.5, max_pause_s=0.0,
                     voiced=0.68, f0_med=130.0, timbre_z=2.3, wavlm_sim=0.72, cps=23.5, pitch_sd_st=1.2, pauses=0.0, utmos=3.1),
                dict(id="fail_o", ref_text=ref, hyp_text="ö merhaba bugün hava çok güzel", wer=0.05, cer=0.02, dur_s=2.1,
                     max_pause_s=0.25, voiced=0.68, f0_med=130.0, timbre_z=1.1, wavlm_sim=0.88, cps=17.7, pitch_sd_st=3.1, pauses=1.0, utmos=3.6),
            ],
            "p_all_fail": [
                dict(id="f1", ref_text=ref, hyp_text=ref, wer=0.25, cer=0.10, dur_s=2.0),
                dict(id="f2", ref_text=ref, hyp_text=ref, wer=0.30, cer=0.15, dur_s=2.0),
            ],
        }
        pairs = R.build_preference_pairs(grouped, min_margin=0.25, profile=self.profile, weights=self.weights, gate=self.gate)
        # p_all_fail must produce zero pairs; p0 must produce BOTH naturalness and pathology pairs
        self.assertTrue(all(p["group_id"] == "p0" for p in pairs))
        types = {p["pair_type"] for p in pairs}
        self.assertEqual(types, {"naturalness", "pathology"})
        for p in pairs:
            self.assertEqual(p["winner"]["id"], "win_nat")
            self.assertGreaterEqual(p["margin"], 0.25)
        # close_tie should NOT be paired because its margin vs win_nat is < 0.25
        losers = {p["loser"]["id"] for p in pairs}
        self.assertNotIn("close_tie", losers)
        self.assertIn("lose_robot", losers)
        self.assertIn("fail_o", losers)

    def test_bradley_terry_weight_recovery(self):
        rng = np.random.default_rng(42)
        keys = ("timbre_z", "wavlm_sim", "pace_err", "pitch_err", "pause_match", "utmos")
        true_w = np.array([1.8, 1.5, 0.9, 1.1, 1.4, 0.6], dtype=np.float64)
        signs = np.array([R.FEATURE_SIGNS[k] for k in keys], dtype=np.float64)

        records = []
        for i in range(400):
            fa = rng.normal(0.0, 1.0, size=len(keys))
            fb = rng.normal(0.0, 1.0, size=len(keys))
            sa = float(np.dot(true_w, signs * fa))
            sb = float(np.dot(true_w, signs * fb))
            p_a = 1.0 / (1.0 + math.exp(-np.clip(sa - sb, -40, 40)))
            a_wins = rng.random() < p_a
            wf, lf = (fa, fb) if a_wins else (fb, fa)
            records.append(dict(
                pair_id=f"pair_{i}",
                text="Merhaba dünya.",
                winner_id="A" if a_wins else "B",
                loser_id="B" if a_wins else "A",
                choice="A" if a_wins else "B",
                winner_features={k: float(v) for k, v in zip(keys, wf)},
                loser_features={k: float(v) for k, v in zip(keys, lf)},
            ))
        # Also include tie rows to verify ties are cleanly skipped
        records.append(dict(pair_id="tie_0", choice="tie", winner_features={}, loser_features={}))

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "preferences.jsonl")
            with open(p, "w", encoding="utf-8") as fh:
                for r in records:
                    fh.write(json.dumps(r) + "\n")

            learned, details = R.fit_reward_weights_from_prefs(p, feature_keys=keys, l2=0.5, return_details=True)

        est_w = np.array([getattr(learned, k) for k in keys], dtype=np.float64)
        cos_sim = float(np.dot(est_w, true_w) / (np.linalg.norm(est_w) * np.linalg.norm(true_w)))
        self.assertEqual(details["n_pairs"], 400)
        self.assertGreater(cos_sim, 0.96, f"Expected weight direction recovery >0.96, got {cos_sim:.4f} (est={est_w})")
        self.assertGreater(details["accuracy"], 0.85)
        self.assertTrue(np.all(est_w > 0.0), est_w)

    def test_waveform_prosody_timbre_and_dead_pause_gate(self):
        import timbre as T
        sr = 24000
        t = np.arange(int(2.2 * sr)) / sr
        # Voiced 130 Hz harmonic signal with slight pitch vibrato -> clean speech-like tone
        f0_t = 130.0 * (2.0 ** (0.15 * np.sin(2 * np.pi * 2.5 * t)))
        phase = 2 * np.pi * np.cumsum(f0_t) / sr
        wav = (0.4 * np.sin(phase) + 0.2 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase)).astype(np.float32)
        ref_prof = T.fit_speaker_profile([(wav, sr), (wav * 0.9, sr)])
        prof = R.TargetVoiceProfile(timbre_ref=ref_prof)
        res_ok = R.score_candidate(
            dict(ref_text="Merhaba bugün hava çok güzel", hyp_text="Merhaba bugün hava çok güzel", wer=0.0, cer=0.0),
            profile=prof,
            wav=wav,
            sr=sr,
        )
        self.assertTrue(res_ok.passed, res_ok.fail_reasons)
        self.assertIn("timbre_z", res_ok.features)
        self.assertLess(res_ok.features["timbre_z"], 0.5)

        # Insert a 1.3s dead pause in the middle -> must fail hard gate!
        wav_dead = np.concatenate([wav[: int(0.6 * sr)], np.zeros(int(1.3 * sr), np.float32), wav[: int(0.6 * sr)]])
        res_dead = R.score_candidate(
            dict(ref_text="Merhaba bugün hava çok güzel", hyp_text="Merhaba bugün hava çok güzel", wer=0.0, cer=0.0),
            profile=prof,
            wav=wav_dead,
            sr=sr,
        )
        self.assertFalse(res_dead.passed)
        self.assertTrue(any("dead_pause" in x for x in res_dead.fail_reasons), res_dead.fail_reasons)


# ==================================================================== 2. LoRA, Replay, AutoAbort Tests
class TestLoRAReplayAndMonitor(unittest.TestCase):
    def test_zero_init_lora_bit_exact_and_grad_flow(self):
        for kind, extra in (("ar_flow", dict(feat="audiovae2")), ("f5_flow", dict(feat="audiovae2"))):
            torch.manual_seed(0)
            model = V.build_model(kind, "tiny", **extra).eval()
            samples = _make_synthetic_samples(2, dim=64, min_frames=10, max_frames=12, seed=1)
            batch = PT.collate_samples(samples, "cpu")

            g1 = torch.Generator().manual_seed(77)
            with torch.no_grad():
                pred_base = PT.compute_flow_predictions(model, batch, generator=g1)

            wrapped = PT.attach_lora(model, r=8, targets=PT.DEFAULT_LORA_TARGETS, freeze_base=True)
            self.assertGreater(len(wrapped), 0, f"No modules wrapped for {kind}")

            # Verify base weights are frozen and LoRA params are trainable
            trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
            self.assertTrue(all(n.endswith((".lora_A", ".lora_B")) for n in trainable_names))
            self.assertGreater(len(trainable_names), 0)

            # Bit-exact at init!
            g2 = torch.Generator().manual_seed(77)
            with torch.no_grad():
                pred_adapted = PT.compute_flow_predictions(model, batch, generator=g2)
            self.assertTrue(
                torch.allclose(pred_base.v, pred_adapted.v, atol=1e-5),
                f"{kind}: max diff {(pred_base.v - pred_adapted.v).abs().max().item()}",
            )

            # Step 1: non-zero gradient into lora_B; after 1 optimizer step, step 2 gets non-zero grad into BOTH A and B!
            model.train()
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
            opt.zero_grad()
            out1 = model(batch["text"], batch["text_mask"], batch["mel"], batch["mel_mask"], batch["speaker"])
            out1["loss"].backward()
            b_grads_step1 = [p.grad.abs().sum().item() for n, p in model.named_parameters() if n.endswith(".lora_B") and p.grad is not None]
            self.assertGreater(sum(b_grads_step1), 0.0, f"{kind}: lora_B received zero gradient on step 1")
            opt.step()

            opt.zero_grad()
            out2 = model(batch["text"], batch["text_mask"], batch["mel"], batch["mel_mask"], batch["speaker"])
            out2["loss"].backward()
            a_grads_step2 = [p.grad.abs().sum().item() for n, p in model.named_parameters() if n.endswith(".lora_A") and p.grad is not None]
            b_grads_step2 = [p.grad.abs().sum().item() for n, p in model.named_parameters() if n.endswith(".lora_B") and p.grad is not None]
            self.assertGreater(sum(a_grads_step2), 0.0, f"{kind}: lora_A received zero gradient after first step")
            self.assertGreater(sum(b_grads_step2), 0.0, f"{kind}: lora_B received zero gradient on step 2")

            # Exported merged state dict loads cleanly into a vanilla model with identical outputs
            merged_sd = PT.export_merged_state_dict(model)
            vanilla = V.MODELS[kind](model.c).eval()
            vanilla.load_state_dict(merged_sd, strict=True)
            model.eval()
            g3 = torch.Generator().manual_seed(99)
            g4 = torch.Generator().manual_seed(99)
            with torch.no_grad():
                v_lora = PT.compute_flow_predictions(model, batch, generator=g3).v
                v_merged = PT.compute_flow_predictions(vanilla, batch, generator=g4).v
            self.assertTrue(torch.allclose(v_lora, v_merged, atol=1e-5))

    def test_replay_batch_mixer_exact_fraction(self):
        target = _make_synthetic_samples(10, seed=1)
        replay = _make_synthetic_samples(12, seed=2)
        mixer = PT.ReplayBatchMixer(target, replay, replay_frac=0.45, batch_size=8, seed=123)
        for _ in range(50):
            batch_items = mixer.next_items()
            self.assertEqual(len(batch_items), 8)
            self.assertTrue(all("is_replay" in it for it in batch_items))
        self.assertAlmostEqual(mixer.realized_replay_frac, 0.45, delta=0.01)

    def test_auto_abort_monitor_triggers_and_rolls_back(self):
        model = V.build_model("ar_flow", "tiny", feat="audiovae2")
        ema = PT.EMA(model, 0.99)
        mon = PT.AutoAbortMonitor(patience=2, max_val_regression=0.10)

        # Good step 10
        w_best = model.stop.weight.detach().clone()
        abort, _ = mon.update(10, 1.00, model=model, ema=ema)
        self.assertFalse(abort)

        # Mutate weights & degrade once (within regression cap)
        with torch.no_grad():
            model.stop.weight.add_(5.0)
        abort, _ = mon.update(20, 1.05, model=model, ema=ema)
        self.assertFalse(abort)

        # Degrade second consecutive eval => triggers patience=2
        abort, reason = mon.update(30, 1.06, model=model, ema=ema)
        self.assertTrue(abort)
        self.assertIn("patience", reason)

        restored = mon.restore_best(model, ema=ema)
        self.assertTrue(restored)
        self.assertTrue(torch.allclose(model.stop.weight, w_best))

        # Immediate regression spike (> max_val_regression)
        mon2 = PT.AutoAbortMonitor(patience=5, max_val_regression=0.10)
        mon2.update(10, 1.00, model=model, ema=ema)
        abort2, reason2 = mon2.update(20, 1.25, model=model, ema=ema)
        self.assertTrue(abort2)
        self.assertIn("val_regression", reason2)

    def test_load_v4_checkpoint_extracts_ema_from_resume_format(self):
        cfg = V.get_config("ar_flow", "tiny", feat="audiovae2")
        model = V.ARFlowTTS(cfg)
        ema_sd = {k: (v.float() + 0.25) for k, v in model.state_dict().items() if v.is_floating_point()}
        with tempfile.TemporaryDirectory() as td:
            ckpt_path = os.path.join(td, "test_resume.pt")
            torch.save(dict(setup=dict(cfg=V.config_to_dict(cfg)), model=model.state_dict(), ema=ema_sd), ckpt_path)
            loaded, loaded_cfg, _, _ = PT.load_v4_checkpoint(ckpt_path, device="cpu", prefer_ema=True)
            self.assertEqual(loaded_cfg.kind, "ar_flow")
            self.assertTrue(torch.allclose(loaded.stop.weight, ema_sd["stop.weight"]))


# ==================================================================== 3. DiffusionNFT & Flow-DPO Math Tests
class TestPreferenceLosses(unittest.TestCase):
    def _verify_preference_loss(self, kind: str, mode: str):
        torch.manual_seed(123)
        model = V.build_model(kind, "tiny", feat="audiovae2")
        # Warm final output layer slightly so gradients flow across all blocks from step 1
        ref_model = PT.clone_frozen_ref(model)
        pairs = _make_pref_pairs(4, dim=64, frames=12, seed=7)
        pb, nb = PT.collate_pref_pairs(pairs, "cpu")

        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        losses = []
        init_gap = None
        final_gap = None

        for step in range(18):
            g = torch.Generator().manual_seed(555)  # fixed (t, eps) to verify monotonic optimization cleanly
            opt.zero_grad()
            if mode == "nft":
                out = PT.diffusion_nft_loss(model, ref_model, pb, nb, beta=1.0, kl_weight=0.01, generator=g)
            else:
                out = PT.flow_dpo_loss(model, ref_model, pb, nb, beta=1.0, stop_dpo_weight=0.1, generator=g)
            loss = out["loss"]
            self.assertTrue(torch.isfinite(loss), f"{kind}/{mode} non-finite loss at step {step}")
            gap = float(out["mse_pos"] - out["mse_neg"])
            if step == 0:
                init_gap = gap
            final_gap = gap
            losses.append(float(loss.detach()))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        self.assertLess(losses[-1], losses[0], f"{kind}/{mode}: loss did not decrease ({losses[0]:.4f} -> {losses[-1]:.4f})")
        self.assertLess(
            final_gap,
            init_gap - 0.05,
            f"{kind}/{mode}: MSE(y+) did not decrease relative to MSE(y-) (gap {init_gap:.4f} -> {final_gap:.4f})",
        )
        # Verify frozen ref was untouched
        self.assertTrue(all(not p.requires_grad for p in ref_model.parameters()))

    def test_diffusion_nft_ar_flow(self):
        self._verify_preference_loss("ar_flow", "nft")

    def test_diffusion_nft_f5_flow(self):
        self._verify_preference_loss("f5_flow", "nft")

    def test_flow_dpo_ar_flow(self):
        self._verify_preference_loss("ar_flow", "dpo")

    def test_flow_dpo_f5_flow(self):
        self._verify_preference_loss("f5_flow", "dpo")

    def test_diffusion_nft_continuous_reward_mode(self):
        torch.manual_seed(9)
        model = V.build_model("ar_flow", "tiny", feat="audiovae2")
        ref = PT.clone_frozen_ref(model)
        batch = PT.collate_samples(_make_synthetic_samples(4, dim=64, min_frames=10, max_frames=10), "cpu")
        r = torch.tensor([1.0, 0.8, 0.2, 0.0])
        out = PT.diffusion_nft_loss(model, ref, batch, neg_batch=None, reward=r, beta=1.0, kl_weight=0.05)
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()
        grad_sum = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
        self.assertGreater(grad_sum, 0.0)

    def test_unequal_length_pairs_and_mel_feature_space(self):
        # Natural y+ with pauses (16 frames) vs rushed y- (10 frames), both Mel (dim=100) and AudioVAE2 (dim=64)
        for kind, feat, dim in (("ar_flow", "mel", 100), ("f5_flow", "mel", 100), ("ar_flow", "audiovae2", 64)):
            torch.manual_seed(33)
            model = V.build_model(kind, "tiny", feat=feat)
            ref = PT.clone_frozen_ref(model)
            rng = np.random.default_rng(33)
            t_ids = np.array(lab.encode_text("Merhaba, bugün nasılsın?"), dtype=np.int64)
            pairs = [
                dict(
                    text_ids=t_ids,
                    pos_feat=rng.standard_normal((16, dim)).astype(np.float32) + 0.8,
                    neg_feat=rng.standard_normal((10, dim)).astype(np.float32) - 0.8,
                    speaker=lab.ME,
                )
                for _ in range(2)
            ]
            pb, nb = PT.collate_pref_pairs(pairs, "cpu")
            out_nft = PT.diffusion_nft_loss(model, ref, pb, nb, beta=1.0, kl_weight=0.05)
            out_dpo = PT.flow_dpo_loss(model, ref, pb, nb, beta=0.5, stop_dpo_weight=0.1)
            self.assertTrue(torch.isfinite(out_nft["loss"]))
            self.assertTrue(torch.isfinite(out_dpo["loss"]))
            (out_nft["loss"] + out_dpo["loss"]).backward()
            grad_sum = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
            self.assertGreater(grad_sum, 0.0)

    def test_velocity_preservation_zero_at_init_and_positive_after_drift(self):
        torch.manual_seed(44)
        model = V.build_model("ar_flow", "tiny", feat="audiovae2")
        ref = PT.clone_frozen_ref(model)
        PT.attach_lora(model, r=8, freeze_base=True)
        batch = PT.collate_samples(_make_synthetic_samples(3, dim=64, min_frames=10, max_frames=12), "cpu")

        # Exact 0 at init because LoRA is zero-initialized
        v_loss0 = PT.velocity_preservation_loss(model, ref, batch, generator=torch.Generator().manual_seed(1))
        self.assertAlmostEqual(float(v_loss0.item()), 0.0, places=6)

        # Perturb LoRA B => velocity_preservation_loss > 0 and flows gradients to LoRA params while ref stays frozen
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n.endswith(".lora_B"):
                    p.fill_(0.1)
        v_loss1 = PT.velocity_preservation_loss(model, ref, batch, generator=torch.Generator().manual_seed(1))
        self.assertGreater(float(v_loss1.item()), 0.0)
        v_loss1.backward()
        lora_grad = sum(p.grad.abs().sum().item() for n, p in model.named_parameters() if n.endswith((".lora_A", ".lora_B")) and p.grad is not None)
        self.assertGreater(lora_grad, 0.0)
        self.assertTrue(all(p.grad is None for p in ref.parameters()))


# ==================================================================== 4. End-to-End CPU Smoke Tests
class TestPosttrainEndToEndSmoke(unittest.TestCase):
    def test_stage2_voice_lock_and_stage4_pref_ar_flow_audiovae2(self):
        torch.manual_seed(0)
        cfg = V.get_config("ar_flow", "tiny", feat="audiovae2")
        model = V.ARFlowTTS(cfg)
        target = _make_synthetic_samples(8, dim=64, min_frames=10, max_frames=14, speaker=lab.ME, seed=1, shift=0.3)
        replay = _make_synthetic_samples(8, dim=64, min_frames=10, max_frames=14, speaker=lab.MALE, seed=2, shift=-0.2)
        val = _make_synthetic_samples(4, dim=64, min_frames=10, max_frames=14, speaker=lab.ME, seed=3, shift=0.3)
        pairs = _make_pref_pairs(6, dim=64, frames=10, seed=4)

        with tempfile.TemporaryDirectory() as td:
            res2 = PT.stage2_voice_lock(
                model,
                cfg,
                target,
                replay,
                val_items=val,
                use_lora=True,
                lora_r=8,
                replay_frac=0.45,
                w_vel=0.5,
                steps=4,
                batch_size=4,
                lr=5e-4,
                warmup=1,
                eval_every=2,
                log_every=2,
                save_every=4,
                patience=5,
                max_val_regression=5.0,
                out_dir=td,
                run_name="ar_s2",
                log=lambda _m: None,
            )
            self.assertEqual(res2["steps_completed"], 4)
            self.assertTrue(os.path.exists(res2["ckpt_path"]))
            self.assertTrue(os.path.exists(os.path.join(td, "ar_s2_metrics.jsonl")))
            self.assertGreater(len(res2["lora_modules"]), 0)

            # Load saved merged EMA checkpoint into a fresh ARFlowTTS (compatible with lab_v4_codec.load_run!)
            loaded, loaded_cfg, _, _ = PT.load_v4_checkpoint(res2["ckpt_path"], device="cpu", prefer_ema=True)
            self.assertEqual(loaded_cfg.n_mels, 64)
            self.assertEqual(loaded_cfg.feat, "audiovae2")

            # Run Stage 4B Flow-DPO starting from Stage 2 EMA checkpoint
            res4 = PT.stage4_preference_train(
                loaded,
                loaded_cfg,
                pairs,
                method="dpo",
                val_pairs=pairs[:2],
                beta=0.5,
                stop_dpo_weight=0.1,
                steps=4,
                batch_size=2,
                lr=5e-4,
                warmup=1,
                eval_every=2,
                log_every=2,
                patience=5,
                max_val_regression=5.0,
                out_dir=td,
                run_name="ar_dpo",
                log=lambda _m: None,
            )
            self.assertEqual(res4["steps_completed"], 4)
            self.assertTrue(math.isfinite(res4["final_loss"]))
            self.assertTrue(os.path.exists(res4["ckpt_path"]))

    def test_stage2_voice_lock_and_stage4_nft_f5_flow(self):
        torch.manual_seed(1)
        cfg = V.get_config("f5_flow", "tiny", feat="audiovae2")
        model = V.F5AlignedFlowTTS(cfg)
        target = _make_synthetic_samples(6, dim=64, min_frames=10, max_frames=14, speaker=lab.ME, seed=11)
        replay = _make_synthetic_samples(6, dim=64, min_frames=10, max_frames=14, speaker=lab.MALE, seed=12)
        val = _make_synthetic_samples(4, dim=64, min_frames=10, max_frames=14, speaker=lab.ME, seed=13)
        pairs = _make_pref_pairs(4, dim=64, frames=10, seed=14)

        with tempfile.TemporaryDirectory() as td:
            res2 = PT.stage2_voice_lock(
                model,
                cfg,
                target,
                replay,
                val_items=val,
                use_lora=False,
                replay_frac=0.45,
                w_vel=0.5,
                steps=3,
                batch_size=4,
                lr=5e-4,
                warmup=1,
                eval_every=3,
                log_every=3,
                patience=5,
                max_val_regression=5.0,
                out_dir=td,
                run_name="f5_s2",
                log=lambda _m: None,
            )
            self.assertEqual(res2["steps_completed"], 3)
            self.assertTrue(os.path.exists(res2["ckpt_path"]))

            loaded, loaded_cfg, _, _ = PT.load_v4_checkpoint(res2["ckpt_path"], device="cpu", prefer_ema=True)
            res4 = PT.stage4_preference_train(
                loaded,
                loaded_cfg,
                pairs,
                method="nft",
                val_pairs=pairs[:2],
                beta=1.0,
                kl_weight=0.05,
                steps=3,
                batch_size=2,
                lr=5e-4,
                warmup=1,
                eval_every=3,
                log_every=3,
                patience=5,
                max_val_regression=5.0,
                out_dir=td,
                run_name="f5_nft",
                log=lambda _m: None,
            )
            self.assertEqual(res4["steps_completed"], 3)
            self.assertTrue(math.isfinite(res4["final_loss"]))
            self.assertTrue(os.path.exists(res4["ckpt_path"]))

    def test_stage1_stage3_stage4_rft_and_cli_smoke(self):
        torch.manual_seed(2)
        cfg = V.get_config("ar_flow", "tiny", feat="audiovae2")
        model = V.ARFlowTTS(cfg)
        clean = _make_synthetic_samples(6, dim=64, min_frames=10, max_frames=16, speaker=lab.ME, seed=21)
        short = _make_synthetic_samples(6, dim=64, min_frames=6, max_frames=12, speaker=lab.ME, seed=22)
        replay = _make_synthetic_samples(6, dim=64, min_frames=10, max_frames=16, speaker=lab.MALE, seed=23)

        # Stage 1 anneal
        r1 = PT.stage1_anneal(model, cfg, clean, steps=2, batch_size=2, lr=5e-4, warmup=1, schedule="wsd", eval_every=2, log_every=2, log=lambda _m: None)
        self.assertEqual(r1["steps_completed"], 2)

        # Stage 3 short utterance SFT
        r3 = PT.stage3_short_utterance(model, cfg, short, replay, max_short_seconds=1.6, fps=25.0, steps=2, batch_size=2, lr=1e-4, warmup=1, eval_every=2, log_every=2, log=lambda _m: None)
        self.assertEqual(r3["steps_completed"], 2)
        self.assertEqual(r3["n_short_kept"], 6)

        # Stage 4A RFT
        ref = "Merhaba, bugün hava çok güzel."
        grouped = {
            "g0": [
                dict(text=ref, ref_text=ref, hyp_text=ref, feat=clean[0]["feat"], speaker=lab.ME,
                     wer=0.04, cer=0.01, dur_s=2.0, max_pause_s=0.25, voiced=0.68, f0_med=130.0,
                     timbre_z=1.1, wavlm_sim=0.92, cps=17.7, pitch_sd_st=3.16, pauses=1.0, utmos=3.7),
                dict(text=ref, ref_text=ref, hyp_text=ref, feat=clean[1]["feat"], speaker=lab.ME,
                     wer=0.00, cer=0.00, dur_s=1.5, max_pause_s=0.0, voiced=0.68, f0_med=130.0,
                     timbre_z=2.4, wavlm_sim=0.70, cps=23.0, pitch_sd_st=1.2, pauses=0.0, utmos=3.0),
                dict(text=ref, ref_text=ref, hyp_text="ö merhaba bugün hava çok güzel", feat=clean[2]["feat"], speaker=lab.ME,
                     wer=0.05, cer=0.02, dur_s=2.0, max_pause_s=0.25, voiced=0.68, f0_med=130.0),
            ]
        }
        r4a = PT.stage4_rft(model, cfg, grouped, replay, min_margin=0.25, steps=2, batch_size=2, lr=1e-4, warmup=1, eval_every=2, log_every=2, log=lambda _m: None)
        self.assertEqual(r4a["n_rft_winners"], 1)
        self.assertEqual(r4a["steps_completed"], 2)

        # CLI end-to-end smoke test with .npz shard + checkpoint file
        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "base.pt")
            torch.save(dict(model=model.state_dict(), cfg=V.config_to_dict(cfg), kind=cfg.kind, mel_norm=None), ckpt)
            tgt_npz = os.path.join(td, "tgt.npz")
            rep_npz = os.path.join(td, "rep.npz")
            _write_npz_shard(tgt_npz, clean)
            _write_npz_shard(rep_npz, replay)
            out_dir = os.path.join(td, "out")
            res_cli = PT.main([
                "--stage", "voice_lock",
                "--ckpt", ckpt,
                "--target_data", tgt_npz,
                "--replay_data", rep_npz,
                "--out", out_dir,
                "--run", "cli_smoke",
                "--steps", "2",
                "--batch_size", "2",
                "--eval_every", "2",
                "--log_every", "2",
                "--device", "cpu",
                "--lora",
                "--lora_r", "4",
            ])
            self.assertEqual(res_cli["steps_completed"], 2)
            self.assertTrue(os.path.exists(os.path.join(out_dir, "cli_smoke.pt")))
            # Verify compatibility with exp/lab_v4_codec.load_run
            m_run, _ = L4.load_run(os.path.join(out_dir, "cli_smoke.pt"), dev="cpu")
            self.assertIsInstance(m_run, V.ARFlowTTS)

    def test_stage2_auto_abort_rollback_and_resume_end_to_end(self):
        torch.manual_seed(55)
        cfg = V.get_config("ar_flow", "tiny", feat="audiovae2")
        model = V.ARFlowTTS(cfg)
        target = _make_synthetic_samples(6, dim=64, min_frames=10, max_frames=12, speaker=lab.ME, seed=51)
        replay = _make_synthetic_samples(6, dim=64, min_frames=10, max_frames=12, speaker=lab.MALE, seed=52)

        # Simulate CER spike at step 2 -> must abort early (before step 6) and restore step 0 weights
        w0 = model.stop.weight.detach().clone()

        def bad_hook(_m, step):
            return dict(val_loss=1.0, val_cer=0.01 if step == 0 else 0.12)

        res_abort = PT.stage2_voice_lock(
            model,
            cfg,
            target,
            replay,
            steps=6,
            batch_size=2,
            lr=1e-2,
            warmup=1,
            eval_every=2,
            log_every=2,
            max_cer=0.05,
            val_hook=bad_hook,
            log=lambda _m: None,
        )
        self.assertTrue(res_abort["aborted"])
        self.assertIn("cer_exceeded", res_abort["abort_reason"])
        self.assertEqual(res_abort["steps_completed"], 2)
        self.assertTrue(torch.allclose(model.stop.weight, w0))

        # Resume test: run 2 steps -> save resume -> resume to 4 steps
        with tempfile.TemporaryDirectory() as td:
            res_p1 = PT.stage2_voice_lock(
                model, cfg, target, replay, steps=2, batch_size=2, lr=1e-4, warmup=1,
                eval_every=2, save_every=2, log_every=2, out_dir=td, run_name="res_test", log=lambda _m: None,
            )
            self.assertEqual(res_p1["steps_completed"], 2)
            self.assertTrue(os.path.exists(os.path.join(td, "res_test_resume.pt")))

            model2 = V.ARFlowTTS(cfg)
            res_p2 = PT.stage2_voice_lock(
                model2, cfg, target, replay, steps=4, batch_size=2, lr=1e-4, warmup=1,
                eval_every=2, save_every=2, log_every=2, out_dir=td, run_name="res_test", resume=True, log=lambda _m: None,
            )
            self.assertEqual(res_p2["steps_completed"], 4)


if __name__ == "__main__":
    unittest.main()
