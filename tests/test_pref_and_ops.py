"""Offline unit tests for exp/pref_studio.py, exp/audit_stage1_and_data.py, and exp/run_v4_data_and_posttrain.sh.

Runs cleanly with both `python3 -m unittest discover -s tests -p "test_pref_and_ops.py" -v` and `pytest`.
Zero network or GPU dependencies.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "exp"))

import audit_stage1_and_data as audit  # noqa: E402
import pref_studio as ps  # noqa: E402


def _write_dummy_wav(path: Path, n_samples: int = 800, sr: int = 16000, freq_hz: float = 220.0) -> None:
    import math

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            val = int(12000 * math.sin(2.0 * math.pi * freq_hz * i / sr))
            frames += struct.pack("<h", val)
        wf.writeframes(bytes(frames))


def _mock_stage1_results() -> dict:
    return {
        "f5_mas_shortcut": {
            "run": "f5_mas_shortcut",
            "model": "f5_flow",
            "preset": "small",
            "cfg": {
                "kind": "f5_flow",
                "feat": "audiovae2",
                "use_mas": True,
                "shortcut": True,
                "flow_repeats": 1,
                "mhc_lanes": 1,
            },
            "real_frac": 0.0,
            "params": 39236561,
            "train_hours": 68.8,
            "steps": 4000,
            "batch_seconds": 320.0,
            "minutes": 20.3,
            "hist": [
                {"step": 1000, "val_loss": 0.82, "val_flow": 0.835, "val_sc": 0.0031, "gap_flow": -0.07, "pick25_wer": 0.036, "pick25_utmos": 2.43, "pick25_pauses": 0.64, "pick25_cps": 20.3},
                {"step": 2000, "val_loss": 0.78, "val_flow": 0.786, "val_sc": 0.0038, "gap_flow": -0.07, "pick25_wer": 0.026, "pick25_utmos": 2.76, "pick25_pauses": 0.52, "pick25_cps": 19.8},
                {"step": 3000, "val_loss": 0.76, "val_flow": 0.767, "val_sc": 0.0041, "gap_flow": -0.08, "pick25_wer": 0.031, "pick25_utmos": 2.66, "pick25_pauses": 0.40, "pick25_cps": 20.1},
                {"step": 4000, "val_loss": 0.73, "val_flow": 0.7259, "val_sc": 0.00348, "val_ctc": 0.0158, "gap_flow": 0.0096, "pick25_wer": 0.036, "pick25_utmos": 2.58, "pick25_pauses": 0.80, "pick25_cps": 19.8},
            ],
            "score": {
                "wer": 0.0128, "cer": 0.0022, "utmos": 2.50, "pauses": 0.64, "cps": 19.8,
                "n_steps": 8, "gen_rtf": 0.008, "mean_len_s": 3.22,
            },
        },
        "ar_dual_cfg_r4": {
            "run": "ar_dual_cfg_r4",
            "model": "ar_flow",
            "preset": "small",
            "cfg": {"kind": "ar_flow", "feat": "mel", "patch": 4, "stop_pos_weight": 10.0, "shortcut": False},
            "real_frac": 0.0,
            "params": 39173115,
            "train_hours": 68.8,
            "steps": 4000,
            "batch_seconds": 320.0,
            "minutes": 39.8,
            "hist": [
                {"step": 1000, "val_loss": 0.24, "val_flow": 0.199, "val_stop": 0.036, "gap_flow": -0.013, "pick25_wer": 0.13, "pick25_utmos": 3.31, "pick25_pauses": 0.16, "pick25_cps": 20.8},
                {"step": 4000, "val_loss": 0.214, "val_flow": 0.1778, "val_stop": 0.0330, "gap_flow": 0.0019, "pick25_wer": 0.047, "pick25_utmos": 3.55, "pick25_pauses": 0.24, "pick25_cps": 21.1},
            ],
            "score": {
                "wer": 0.0217, "cer": 0.0044, "utmos": 3.57, "pauses": 0.22, "cps": 21.7,
                "n_steps": 16, "gen_rtf": 0.353, "mean_len_s": 2.83,
            },
        },
        "ar_vae2_frontier": {
            "run": "ar_vae2_frontier",
            "model": "ar_flow",
            "preset": "small",
            "cfg": {
                "kind": "ar_flow", "feat": "audiovae2", "patch": 2,
                "stop_pos_weight": 10.0, "input_noise": 0.05, "shortcut": True,
            },
            "real_frac": 0.0,
            "params": 39526247,
            "train_hours": 68.8,
            "steps": 5333,
            "batch_seconds": 240.0,
            "minutes": 61.0,
            "hist": [
                {"step": 1333, "pick25_wer": 0.34, "pick25_utmos": 2.51, "pick25_pauses": 0.48, "pick25_cps": 25.0},
                {"step": 2666, "pick25_wer": 0.146, "pick25_utmos": 2.81, "pick25_pauses": 0.28, "pick25_cps": 38.3},
                {"step": 5333, "val_loss": 0.565, "val_flow": 0.6890, "val_stop": 0.0429, "val_sc": 0.00236, "gap_flow": 0.0206},
            ],
            "score": {
                "wer": 0.1036, "cer": 0.0827, "utmos": 3.17, "pauses": 0.34, "cps": 26.3,
                "n_steps": 8, "gen_rtf": 0.152, "mean_len_s": 3.57,
            },
        },
        "f5_flow": {
            "run": "f5_flow",
            "model": "f5_flow",
            "preset": "small",
            "cfg": {"kind": "f5_flow", "feat": "mel", "use_mas": False, "shortcut": False},
            "real_frac": 0.0,
            "params": 38618357,
            "train_hours": 68.8,
            "steps": 4000,
            "batch_seconds": 320.0,
            "minutes": 20.5,
            "hist": [{"step": 4000, "val_loss": 0.188, "val_flow": 0.1867, "gap_flow": -0.0097}],
            "score": {
                "wer": 0.3568, "cer": 0.1398, "utmos": 3.52, "pauses": 0.77, "cps": 18.1,
                "n_steps": 16, "gen_rtf": 0.010, "mean_len_s": 3.39,
            },
        },
        "dual_ar_mimi16": {
            "run": "dual_ar_mimi16",
            "model": "dual_ar_mimi16",
            "preset": "small",
            "cfg": {"kind": "dual_ar_mimi16", "feat": "mel"},
            "real_frac": 0.0,
            "params": 43811540,
            "train_hours": 69.1,
            "steps": 4000,
            "batch_seconds": 320.0,
            "minutes": 18.7,
            "hist": [{"step": 4000, "val_loss": 4.7736, "gap_loss": 0.1655}],
            "score": {
                "wer": 0.0166, "cer": 0.0029, "utmos": 2.79, "pauses": 0.37, "cps": 20.0,
                "n_steps": 16, "gen_rtf": 0.075, "mean_len_s": 3.10,
            },
        },
    }


class TestPrefStudio(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_pref_studio_"))
        self.dir_a = self.tmp / "model_a"
        self.dir_b = self.tmp / "model_b"
        for i in range(6):
            _write_dummy_wav(self.dir_a / f"s{i:02d}.wav", freq_hz=200 + 20 * i)
            _write_dummy_wav(self.dir_b / f"s{i:02d}.wav", freq_hz=300 + 20 * i)
        self.texts_path = self.tmp / "texts.json"
        self.texts_path.write_text(
            json.dumps({f"s{i:02d}": f"Merhaba dünya cümle {i}." for i in range(6)}, ensure_ascii=False),
            encoding="utf-8",
        )
        self.feats_a = self.tmp / "feats_a.json"
        self.feats_b = self.tmp / "feats_b.json"
        self.feats_a.write_text(
            json.dumps({f"s{i:02d}": {"timbre_z": 1.15, "pauses": 1, "cps": 17.8} for i in range(6)}),
            encoding="utf-8",
        )
        self.feats_b.write_text(
            json.dumps({f"s{i:02d}": {"timbre_z": 1.75, "pauses": 0, "cps": 22.5} for i in range(6)}),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_blind_randomization_deterministic_and_balanced(self) -> None:
        pairs = ps.pairs_from_dirs(
            str(self.dir_a), str(self.dir_b),
            label_a="natural_v4", label_b="robotic_v3",
            texts=ps.load_text_map(str(self.texts_path)),
            features_a=ps.load_feature_map(str(self.feats_a)),
            features_b=ps.load_feature_map(str(self.feats_b)),
        )
        self.assertEqual(len(pairs), 6)

        b1 = ps.blind_shuffle_pairs(pairs, seed=123)
        b2 = ps.blind_shuffle_pairs(pairs, seed=123)
        b3 = ps.blind_shuffle_pairs(pairs, seed=999)
        self.assertEqual([x["swapped"] for x in b1], [x["swapped"] for x in b2])
        self.assertNotEqual([x["swapped"] for x in b1], [x["swapped"] for x in b3])
        # Both True and False appear across 6 items for seed=123
        self.assertTrue(any(x["swapped"] for x in b1) and any(not x["swapped"] for x in b1))

    def test_unblind_export_schema_and_values(self) -> None:
        pairs = ps.pairs_from_dirs(
            str(self.dir_a), str(self.dir_b),
            label_a="natural_v4", label_b="robotic_v3",
            texts=ps.load_text_map(str(self.texts_path)),
            features_a=ps.load_feature_map(str(self.feats_a)),
            features_b=ps.load_feature_map(str(self.feats_b)),
        )
        blinded = ps.blind_shuffle_pairs(pairs, seed=42)
        expected_keys = {
            "pair_id", "text", "winner_id", "loser_id", "winner_wav", "loser_wav",
            "choice", "tags", "winner_features", "loser_features",
        }
        for bp in blinded:
            # Always pick whichever blind side holds "natural_v4"
            side = "A" if bp["A"]["id"] == "natural_v4" else "B"
            rec = ps.unblind_choice(bp, side, tags=["better pauses", "better timbre"])
            self.assertEqual(set(rec.keys()), expected_keys)
            self.assertEqual(rec["winner_id"], "natural_v4")
            self.assertEqual(rec["loser_id"], "robotic_v3")
            self.assertEqual(rec["choice"], side)
            self.assertEqual(rec["winner_features"]["timbre_z"], 1.15)
            self.assertEqual(rec["loser_features"]["timbre_z"], 1.75)

        tie_rec = ps.unblind_choice(blinded[0], "tie", tags=["pronunciation error"])
        self.assertEqual(set(tie_rec.keys()), expected_keys)
        self.assertIsNone(tie_rec["winner_id"])
        self.assertEqual(tie_rec["choice"], "tie")

    def test_html_generation_base64_and_relative_and_js_syntax(self) -> None:
        out_embed = self.tmp / "studio_embed.html"
        rc = ps.main([
            "--dir_a", str(self.dir_a),
            "--dir_b", str(self.dir_b),
            "--label_a", "SECRET_ALPHA",
            "--label_b", "SECRET_BETA",
            "--texts", str(self.texts_path),
            "--features_a", str(self.feats_a),
            "--features_b", str(self.feats_b),
            "--seed", "7",
            "--out", str(out_embed),
        ])
        self.assertEqual(rc, 0)
        html_text = out_embed.read_text(encoding="utf-8")
        # Blind UI must NOT expose raw model labels outside the base64 hidden key
        self.assertNotIn("SECRET_ALPHA", html_text)
        self.assertNotIn("SECRET_BETA", html_text)
        self.assertIn("data:audio/wav;base64,", html_text)
        self.assertIn("Export preferences.jsonl", html_text)
        for tag in ps.DEFAULT_TAGS:
            self.assertIn(tag, html_text)

        # Decode hidden key and confirm un-blinding payload is intact
        m = re.search(r'const HIDDEN_KEY_B64 = "([^"]+)";', html_text)
        self.assertIsNotNone(m)
        decoded_key = json.loads(base64.b64decode(m.group(1)).decode("utf-8"))
        self.assertEqual(len(decoded_key), 6)
        first_meta = next(iter(decoded_key.values()))
        self.assertEqual({first_meta["A"]["id"], first_meta["B"]["id"]}, {"SECRET_ALPHA", "SECRET_BETA"})

        # Verify embedded JS parses cleanly via node or macOS JavaScriptCore (jsc)
        js_m = re.search(r"<script>\n(.*)\n</script>", html_text, re.DOTALL)
        self.assertIsNotNone(js_m)
        js_src = js_m.group(1)
        jsc_path = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
        if shutil.which("node"):
            js_file = self.tmp / "check.js"
            js_file.write_text(js_src, encoding="utf-8")
            proc = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=f"JS syntax error: {proc.stderr}")
        elif jsc_path.exists():
            js_file = self.tmp / "check_jsc.js"
            js_file.write_text(f"new Function({js_src!r});\n", encoding="utf-8")
            proc = subprocess.run([str(jsc_path), str(js_file)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=f"JSC syntax error: {proc.stderr}")

        # Test relative audio mode
        out_rel = self.tmp / "studio_rel.html"
        rc_rel = ps.main([
            "--dir_a", str(self.dir_a), "--dir_b", str(self.dir_b),
            "--relative", "--out", str(out_rel),
        ])
        self.assertEqual(rc_rel, 0)
        rel_html = out_rel.read_text(encoding="utf-8")
        self.assertNotIn("data:audio/wav;base64,", rel_html)
        self.assertIn("model_a/s00.wav", rel_html)

    def test_manifest_mode_and_summarize(self) -> None:
        manifest = self.tmp / "rollouts.jsonl"
        rows = [
            {
                "prompt_id": "p1",
                "text": "Bugün hava çok güzel, yürüyüşe çıkalım.",
                "candidates": [
                    {"id": "f5_mas", "wav": str(self.dir_a / "s00.wav"), "features": {"timbre_z": 1.18}},
                    {"id": "ar_mel", "wav": str(self.dir_b / "s00.wav"), "features": {"timbre_z": 1.65}},
                ],
            },
            {
                "prompt_id": "p2",
                "text": "Yarın sabah onda toplantımız var.",
                "candidates": [
                    {"id": "f5_mas", "wav": str(self.dir_a / "s01.wav"), "features": {"timbre_z": 1.20}},
                    {"id": "ar_mel", "wav": str(self.dir_b / "s01.wav"), "features": {"timbre_z": 1.70}},
                ],
            },
        ]
        manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        out_html = self.tmp / "manifest_studio.html"
        self.assertEqual(ps.main(["--manifest", str(manifest), "--out", str(out_html)]), 0)
        self.assertTrue(out_html.is_file())

        # Create synthetic preferences.jsonl and run --summarize
        prefs = self.tmp / "preferences.jsonl"
        pref_rows = [
            {"pair_id": "p1", "text": "t1", "winner_id": "f5_mas", "loser_id": "ar_mel", "winner_wav": "a.wav", "loser_wav": "b.wav", "choice": "A", "tags": ["better pauses", "less robotic"], "winner_features": {}, "loser_features": {}},
            {"pair_id": "p2", "text": "t2", "winner_id": "f5_mas", "loser_id": "ar_mel", "winner_wav": "a.wav", "loser_wav": "b.wav", "choice": "B", "tags": ["better pauses"], "winner_features": {}, "loser_features": {}},
            {"pair_id": "p3", "text": "t3", "winner_id": "f5_mas", "loser_id": "v3_base", "winner_wav": "a.wav", "loser_wav": "c.wav", "choice": "A", "tags": ["better timbre"], "winner_features": {}, "loser_features": {}},
            {"pair_id": "p4", "text": "t4", "winner_id": "ar_mel", "loser_id": "v3_base", "winner_wav": "b.wav", "loser_wav": "c.wav", "choice": "A", "tags": ["less robotic"], "winner_features": {}, "loser_features": {}},
            {"pair_id": "p5", "text": "t5", "winner_id": None, "loser_id": None, "winner_wav": None, "loser_wav": None, "choice": "tie", "tags": ["pronunciation error"], "winner_features": {}, "loser_features": {}},
        ]
        prefs.write_text("\n".join(json.dumps(r) for r in pref_rows) + "\n", encoding="utf-8")
        summary = ps.summarize_preferences(str(prefs))
        self.assertEqual(summary["total_records"], 5)
        self.assertEqual(summary["decisive"], 4)
        self.assertEqual(summary["ties"], 1)
        order = [row["model_id"] for row in summary["leaderboard"]]
        self.assertEqual(order, ["f5_mas", "ar_mel", "v3_base"])
        self.assertGreater(summary["leaderboard"][0]["elo"], summary["leaderboard"][1]["elo"])
        self.assertGreater(summary["leaderboard"][1]["elo"], summary["leaderboard"][2]["elo"])
        self.assertEqual(summary["tags_total"]["better pauses"], 2)

        text_out = ps.format_summary(summary)
        self.assertIn("f5_mas", text_out)
        self.assertIn("better pauses", text_out)


class TestStage1Audit(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_stage1_audit_"))
        self.mock_json = self.tmp / "results_v4.json"
        self.mock_json.write_text(json.dumps(_mock_stage1_results()), encoding="utf-8")

        self.nat_dir = self.tmp / "nat"
        (self.nat_dir / "run1").mkdir(parents=True)
        (self.nat_dir / "run1" / "rows.json").write_text(
            json.dumps([
                {"kind": "real", "chars_per_s": 17.7, "pauses": 1, "pitch_sd_st": 3.16, "voiced": 0.65},
                {"kind": "clone", "chars_per_s": 24.2, "pauses": 0, "pitch_sd_st": 4.38, "voiced": 0.69},
                {"kind": "slow", "chars_per_s": 21.3, "pauses": 0, "pitch_sd_st": 3.79, "voiced": 0.78},
            ]),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_analyze_and_render_markdown_on_mock(self) -> None:
        report = audit.analyze_results(
            json.loads(self.mock_json.read_text(encoding="utf-8")),
            nat_dir=str(self.nat_dir),
            bakeoff_path=None,
        )
        runs = {r["run"]: r for r in report["runs"]}
        self.assertEqual(runs["dual_ar_mimi16"]["feat"], "mimi16")
        self.assertEqual(runs["f5_mas_shortcut"]["feat"], "audiovae2")
        self.assertAlmostEqual(report["diagnostics"]["ar_vae2_frontier"]["effective_stop_boost_vs_mel"], 1.88, places=2)
        self.assertEqual(report["diagnostics"]["ar_vae2_frontier"]["peak_pick25_cps"]["cps"], 38.3)
        self.assertEqual(report["diagnostics"]["f5_mas_shortcut"]["peak_pick25_utmos"]["step"], 2000)
        self.assertGreater(report["diagnostics"]["ar_dual_cfg_r4"]["pause_deficit_factor"], 4.0)

        md = audit.render_markdown(report)
        for token in (
            "ar_vae2_frontier", "f5_mas_shortcut", "ar_dual_cfg_r4",
            "17.7 cps", "1.00", "38.3", "stop_pos_weight", "2.50", "3.57", "0.22",
            "24.20 cps",
        ):
            self.assertIn(token, md)
        # Dynamic nat_run1 summary must not leak hardcoded numbers from real disk data
        self.assertNotIn("24.23 cps", md)
        self.assertNotIn("0.56 → 0.19", md)

    def test_audit_cli_writes_output(self) -> None:
        out_md = self.tmp / "audit.md"
        rc = audit.main([
            "--results", str(self.mock_json),
            "--nat", str(self.nat_dir),
            "--bakeoff", str(self.tmp / "missing_bakeoff.json"),
            "--out", str(out_md),
        ])
        self.assertEqual(rc, 0)
        content = out_md.read_text(encoding="utf-8")
        self.assertIn("# Stage-1 Diagnostic Audit", content)
        self.assertIn("`f5_mas_shortcut`", content)


class TestColabOrchestrator(unittest.TestCase):
    SCRIPT = REPO_ROOT / "exp" / "run_v4_data_and_posttrain.sh"
    ALL_STAGES = (
        "data_cache",
        "voxcpm_lora",
        "distill_v2",
        "mine_short",
        "anneal",
        "voice_lock",
        "short_sft",
        "rft",
        "nft",
        "dpo",
    )

    def _run_sh(self, *args: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env["DRY_RUN"] = "1"
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["bash", str(self.SCRIPT), *args],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )

    def test_bash_syntax_and_help(self) -> None:
        chk = subprocess.run(["bash", "-n", str(self.SCRIPT)], capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, msg=chk.stderr)
        hlp = self._run_sh("--help")
        self.assertEqual(hlp.returncode, 0)
        self.assertIn("GPU SIZING RULE", hlp.stdout)

    def test_dry_run_every_stage(self) -> None:
        expected_snippets = {
            "data_cache": ("-m pipeline.sources_v2", "--source alania_synth", "--source alania_captions", "--source antalia_voice", "--tts_threshold"),
            "voxcpm_lora": ("pipeline/distill_v2.py", "--prep_lora", "run_lora_colab.sh"),
            "distill_v2": ("pipeline/distill_v2.py", "--max_timbre_z", "--max_start_cer", "--cache_audiovae2"),
            "mine_short": ("pipeline/short_utterances.py", "--in_dir", "--min_words 1", "--max_words 3", "--max_dur 1.6", "--speaker 6", "--cache_audiovae2"),
            "anneal": ("exp/posttrain_v4.py", "--stage anneal", "--target_data", "--speaker 6", "--resume"),
            "voice_lock": ("exp/posttrain_v4.py", "--stage voice_lock", "/me_distill_v2/audiovae2", "--speaker 6", "--replay_frac 0.45", "--w_vel 0.5"),
            "short_sft": ("exp/posttrain_v4.py", "--stage short_sft", "/me_short_mms/audiovae2", "/me_distill_v2/audiovae2", "--speaker 6", "--max_short_seconds 1.6", "--replay_frac 0.50"),
            "rft": ("exp/posttrain_v4.py", "--stage rft", "--rollout_manifest", "--replay_data", "--speaker 6"),
            "nft": ("exp/posttrain_v4.py", "--stage nft", "--pref_manifest", "--kl_weight", "--speaker 6"),
            "dpo": ("exp/posttrain_v4.py", "--stage dpo", "--pref_manifest", "--stop_dpo_weight", "--speaker 6"),
        }
        for stage in self.ALL_STAGES:
            proc = self._run_sh(stage)
            self.assertEqual(proc.returncode, 0, msg=f"stage={stage} failed: {proc.stderr}")
            for snip in expected_snippets[stage]:
                self.assertIn(snip, proc.stdout, msg=f"Missing {snip!r} in dry-run of {stage}")

    def test_dry_run_all_stages_and_auto_unassign(self) -> None:
        proc = self._run_sh(extra_env={"AUTO_UNASSIGN": "1", "USE_LORA": "1"})
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("google.colab", proc.stdout)
        self.assertIn("runtime.unassign()", proc.stdout)
        self.assertIn("--lora_r 32", proc.stdout)

    def test_gpu_sizing_warning_on_a100_not_l4(self) -> None:
        a100 = self._run_sh("voice_lock", extra_env={"MOCK_GPU_NAME": "NVIDIA A100-SXM4-80GB, 81920 MiB"})
        self.assertEqual(a100.returncode, 0)
        self.assertIn("GEMINI.md GPU Sizing Rule", a100.stderr)
        self.assertIn("13.10 units/hr", a100.stderr)

        l4 = self._run_sh("voice_lock", extra_env={"MOCK_GPU_NAME": "NVIDIA L4, 23034 MiB"})
        self.assertEqual(l4.returncode, 0)
        self.assertNotIn("GEMINI.md GPU Sizing Rule", l4.stderr)

    def test_unknown_stage_rejected(self) -> None:
        proc = self._run_sh("bogus_stage")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("unknown stage", proc.stderr)


if __name__ == "__main__":
    unittest.main()
