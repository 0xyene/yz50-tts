#!/usr/bin/env python3
"""Zero-dependency blind A/B listening & human preference labeling studio for yz50-tts.

Generates a standalone dark-mode HTML file for Alperen's ear (blind Sample A vs Sample B,
deterministic left/right shuffle, keyboard shortcuts, naturalness tags, 1-click export to
un-blinded `preferences.jsonl` consumable by Bradley-Terry weight fitting in `exp/reward.py`
and DiffusionNFT / Flow-DPO in `exp/posttrain_v4.py`).

Also provides `--summarize preferences.jsonl` for win-rates, pairwise head-to-head counts,
Bradley-Terry / Elo ratings, and tag breakdowns (pure Python stdlib, zero external deps).

Examples:
  # Compare two WAV directories (matched by filename stem):
  python3 exp/pref_studio.py --dir_a runs/model_a --dir_b runs/model_b \
      --label_a ar_vae2 --label_b f5_mas --out pref_ab.html

  # Build blind pairs from a multi-seed rollout manifest JSONL:
  python3 exp/pref_studio.py --manifest runs/rollouts.jsonl --out pref_rollouts.html

  # Summarize exported human preferences:
  python3 exp/pref_studio.py --summarize preferences.jsonl
"""
from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import html as html_lib
import itertools
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

DEFAULT_TAGS = (
    "better pauses",
    "better timbre",
    "less robotic",
    "pronunciation error",
)

MIME_BY_EXT = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
}


def _load_json_or_jsonl(path: str) -> Any:
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_text_map(path: str | None) -> dict[str, str]:
    """Load stem/id -> sentence text mapping from JSON dict, JSONL, or plain line-per-index TXT."""
    if not path:
        return {}
    p = Path(path)
    if p.suffix.lower() == ".txt":
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return {str(i): ln for i, ln in enumerate(lines)}
    data = _load_json_or_jsonl(path)
    if isinstance(data, dict):
        return {str(k): str(v) for k, v in data.items()}
    out: dict[str, str] = {}
    for i, row in enumerate(data):
        if isinstance(row, dict):
            key = str(row.get("id", row.get("stem", row.get("pair_id", i))))
            out[key] = str(row.get("text", row.get("ref", "")))
            if "wav" in row:
                out[Path(str(row["wav"])).stem] = out[key]
    return out


def load_feature_map(path: str | None) -> dict[str, dict[str, Any]]:
    """Load stem/id -> numeric feature dict from JSON or JSONL."""
    if not path:
        return {}
    data = _load_json_or_jsonl(path)
    if isinstance(data, dict):
        return {str(k): dict(v) for k, v in data.items() if isinstance(v, dict)}
    out: dict[str, dict[str, Any]] = {}
    for i, row in enumerate(data):
        if not isinstance(row, dict):
            continue
        key = str(row.get("id", row.get("candidate_id", row.get("stem", i))))
        feats = row.get("features")
        if isinstance(feats, dict):
            out[key] = dict(feats)
        else:
            out[key] = {
                k: v for k, v in row.items()
                if k not in ("id", "candidate_id", "stem", "wav", "audio", "text", "model")
                and isinstance(v, (int, float, bool))
            }
        if "wav" in row:
            out[Path(str(row["wav"])).stem] = out[key]
    return out


def _audio_files_in_dir(directory: str) -> list[Path]:
    exts = set(MIME_BY_EXT)
    return sorted(p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower() in exts)


def pairs_from_dirs(
    dir_a: str,
    dir_b: str,
    label_a: str | None = None,
    label_b: str | None = None,
    texts: dict[str, str] | None = None,
    features_a: dict[str, dict[str, Any]] | None = None,
    features_b: dict[str, dict[str, Any]] | None = None,
    match_by: str = "stem",
) -> list[dict[str, Any]]:
    """Pair audio files from two directories by filename stem (default) or sorted index."""
    texts = texts or {}
    features_a = features_a or {}
    features_b = features_b or {}
    lbl_a = label_a or Path(dir_a).resolve().name
    lbl_b = label_b or Path(dir_b).resolve().name

    files_a = _audio_files_in_dir(dir_a)
    files_b = _audio_files_in_dir(dir_b)
    if not files_a or not files_b:
        raise ValueError(f"Expected audio files in both {dir_a} ({len(files_a)}) and {dir_b} ({len(files_b)})")

    matched: list[tuple[str, Path, Path]] = []
    if match_by == "stem":
        map_a = {p.stem: p for p in files_a}
        map_b = {p.stem: p for p in files_b}
        common = sorted(set(map_a) & set(map_b))
        if not common:
            raise ValueError(
                f"No matching audio stems between {dir_a} and {dir_b}; pass --match_by index to pair by order"
            )
        matched = [(stem, map_a[stem], map_b[stem]) for stem in common]
    elif match_by == "index":
        n = min(len(files_a), len(files_b))
        matched = [(f"idx_{i:04d}", files_a[i], files_b[i]) for i in range(n)]
    else:
        raise ValueError(f"Unknown match_by={match_by!r}; expected 'stem' or 'index'")

    pairs: list[dict[str, Any]] = []
    for i, (key, pa, pb) in enumerate(matched):
        text = texts.get(key) or texts.get(pa.stem) or texts.get(str(i)) or key
        pairs.append({
            "pair_id": f"pair_{i + 1:04d}_{key}",
            "text": text,
            "cand_0": {
                "id": lbl_a,
                "wav": str(pa),
                "features": dict(features_a.get(pa.stem, features_a.get(key, {}))),
            },
            "cand_1": {
                "id": lbl_b,
                "wav": str(pb),
                "features": dict(features_b.get(pb.stem, features_b.get(key, {}))),
            },
        })
    return pairs


def pairs_from_manifest(
    manifest_path: str,
    max_pairs_per_prompt: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build candidate pairs from a rollout manifest JSONL.

    Supports:
      1) Grouped rows: {"prompt_id": ..., "text": ..., "candidates": [{"id", "wav", "features"}, ...]}
      2) Flat rollout rows: {"prompt_id"/"text": ..., "candidate_id"/"model"/"id": ..., "wav"/"audio": ..., "features": {...}}
      3) Explicit pair rows: {"pair_id": ..., "text": ..., "a": {...}, "b": {...}}
    """
    rows = _load_json_or_jsonl(manifest_path)
    if not isinstance(rows, list):
        raise ValueError("Manifest must be a JSON list or JSONL")

    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []
    flat_groups: dict[str, dict[str, Any]] = collections.OrderedDict()

    def _norm_cand(raw: dict[str, Any], fallback_id: str) -> dict[str, Any]:
        wav = raw.get("wav") or raw.get("audio") or raw.get("path")
        if not wav:
            raise ValueError(f"Candidate missing 'wav'/'audio' path: {raw}")
        cid = str(
            raw.get("candidate_id")
            or raw.get("model")
            or raw.get("id")
            or raw.get("label")
            or fallback_id
        )
        feats = raw.get("features")
        if not isinstance(feats, dict):
            feats = {
                k: v for k, v in raw.items()
                if k not in ("id", "candidate_id", "model", "label", "wav", "audio", "path", "text", "prompt_id", "pair_id")
                and isinstance(v, (int, float, bool))
            }
        return {"id": cid, "wav": str(wav), "features": dict(feats)}

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        if "a" in row and "b" in row and isinstance(row["a"], dict) and isinstance(row["b"], dict):
            pairs.append({
                "pair_id": str(row.get("pair_id", f"pair_{len(pairs) + 1:04d}")),
                "text": str(row.get("text", "")),
                "cand_0": _norm_cand(row["a"], "cand_0"),
                "cand_1": _norm_cand(row["b"], "cand_1"),
            })
        elif "candidates" in row and isinstance(row["candidates"], list):
            pid = str(row.get("prompt_id", row.get("id", f"prompt_{idx:04d}")))
            text = str(row.get("text", pid))
            cands = [_norm_cand(c, f"c{j}") for j, c in enumerate(row["candidates"])]
            combos = list(itertools.combinations(range(len(cands)), 2))
            if max_pairs_per_prompt > 0 and len(combos) > max_pairs_per_prompt:
                combos = rng.sample(combos, max_pairs_per_prompt)
            for k, (i0, i1) in enumerate(combos):
                pairs.append({
                    "pair_id": f"{pid}_cmp{k + 1}",
                    "text": text,
                    "cand_0": cands[i0],
                    "cand_1": cands[i1],
                })
        else:
            pid = str(row.get("prompt_id", row.get("text", f"prompt_{idx:04d}")))
            text = str(row.get("text", pid))
            grp = flat_groups.setdefault(pid, {"text": text, "candidates": []})
            grp["candidates"].append(_norm_cand(row, f"c{len(grp['candidates'])}"))

    for pid, grp in flat_groups.items():
        cands = grp["candidates"]
        combos = list(itertools.combinations(range(len(cands)), 2))
        if max_pairs_per_prompt > 0 and len(combos) > max_pairs_per_prompt:
            combos = rng.sample(combos, max_pairs_per_prompt)
        for k, (i0, i1) in enumerate(combos):
            pairs.append({
                "pair_id": f"{pid}_cmp{k + 1}",
                "text": grp["text"],
                "cand_0": cands[i0],
                "cand_1": cands[i1],
            })

    if not pairs:
        raise ValueError(f"No comparable candidate pairs found in {manifest_path}")
    return pairs


def blind_shuffle_pairs(pairs: list[dict[str, Any]], seed: int = 42, shuffle_order: bool = False) -> list[dict[str, Any]]:
    """Deterministically assign cand_0 / cand_1 to blind sides A (left) and B (right)."""
    rng = random.Random(seed)
    blinded: list[dict[str, Any]] = []
    for p in pairs:
        swap = bool(rng.getrandbits(1))
        left = p["cand_1"] if swap else p["cand_0"]
        right = p["cand_0"] if swap else p["cand_1"]
        blinded.append({
            "pair_id": p["pair_id"],
            "text": p["text"],
            "swapped": swap,
            "A": dict(left),
            "B": dict(right),
        })
    if shuffle_order:
        rng.shuffle(blinded)
    return blinded


def unblind_choice(blind_pair: dict[str, Any], choice: str, tags: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
    """Convert a blind UI choice ('A', 'B', or 'tie') into the un-blinded preferences.jsonl record.

    Schema matches Bradley-Terry weight fitting (`exp/reward.py`) and DiffusionNFT/Flow-DPO (`exp/posttrain_v4.py`):
      {"pair_id", "text", "winner_id", "loser_id", "winner_wav", "loser_wav",
       "choice", "tags", "winner_features", "loser_features"}
    """
    norm_choice = choice.strip()
    if norm_choice.lower() in ("1", "a", "left"):
        win, lose, canon = blind_pair["A"], blind_pair["B"], "A"
    elif norm_choice.lower() in ("2", "b", "right"):
        win, lose, canon = blind_pair["B"], blind_pair["A"], "B"
    elif norm_choice.lower() in ("3", "tie", "both_bad", "draw"):
        return {
            "pair_id": blind_pair["pair_id"],
            "text": blind_pair["text"],
            "winner_id": None,
            "loser_id": None,
            "winner_wav": None,
            "loser_wav": None,
            "choice": "tie",
            "tags": list(tags),
            "winner_features": {},
            "loser_features": {},
        }
    else:
        raise ValueError(f"Unsupported choice {choice!r}; expected 'A', 'B', or 'tie'")

    return {
        "pair_id": blind_pair["pair_id"],
        "text": blind_pair["text"],
        "winner_id": win["id"],
        "loser_id": lose["id"],
        "winner_wav": win["wav"],
        "loser_wav": lose["wav"],
        "choice": canon,
        "tags": list(tags),
        "winner_features": dict(win.get("features") or {}),
        "loser_features": dict(lose.get("features") or {}),
    }


def _encode_audio_src(wav_path: str, out_html_path: str, embed: bool) -> str:
    p = Path(wav_path)
    if embed:
        raw = p.read_bytes()
        mime = MIME_BY_EXT.get(p.suffix.lower(), "audio/wav")
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:{mime};base64,{b64}"
    rel = os.path.relpath(p.resolve(), Path(out_html_path).resolve().parent)
    return rel.replace(os.sep, "/")


def build_html(
    blinded_pairs: list[dict[str, Any]],
    out_html_path: str,
    embed: bool = True,
    title: str = "yz50-tts Blind A/B Preference Studio",
    tags: tuple[str, ...] = DEFAULT_TAGS,
) -> str:
    """Render a self-contained dark-mode blind A/B preference HTML studio."""
    # Payload separates visible blind playback items from hidden un-blinding metadata.
    items_payload = []
    hidden_key = {}
    for p in blinded_pairs:
        pid = p["pair_id"]
        items_payload.append({
            "pair_id": pid,
            "text": p["text"],
            "src_a": _encode_audio_src(p["A"]["wav"], out_html_path, embed=embed),
            "src_b": _encode_audio_src(p["B"]["wav"], out_html_path, embed=embed),
        })
        hidden_key[pid] = {
            "A": {
                "id": p["A"]["id"],
                "wav": p["A"]["wav"],
                "features": p["A"].get("features") or {},
            },
            "B": {
                "id": p["B"]["id"],
                "wav": p["B"]["wav"],
                "features": p["B"].get("features") or {},
            },
        }

    session_sig = hashlib.sha256(
        json.dumps([it["pair_id"] for it in items_payload], ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]

    # Escape </script> defensively in JSON blobs embedded in <script>
    def _safe_json(obj: Any) -> str:
        return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")

    items_json = _safe_json(items_payload)
    # Encode un-blinding key in base64 so casual scrolling in DevTools doesn't spoil blind listening
    key_b64 = base64.b64encode(json.dumps(hidden_key, ensure_ascii=False).encode("utf-8")).decode("ascii")
    tags_json = _safe_json(list(tags))
    esc_title = html_lib.escape(title)

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc_title}</title>
<style>
  :root {{
    --bg: #0d1117;
    --panel: #161b22;
    --panel-2: #1f2630;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --green: #3fb950;
    --amber: #d29922;
    --red: #f85149;
    --purple: #bc8cff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
  }}
  .wrap {{
    max-width: 980px;
    margin: 0 auto;
    padding: 20px 18px 48px;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 16px;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--border);
  }}
  h1 {{ margin: 0; font-size: 20px; font-weight: 650; letter-spacing: -0.01em; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-top: 2px; }}
  .controls-top {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
  button {{
    font: inherit;
    color: var(--text);
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 13px;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s, transform 0.06s;
  }}
  button:hover {{ border-color: var(--accent); background: #263040; }}
  button:active {{ transform: translateY(1px); }}
  button.primary {{
    background: #1f6feb;
    border-color: #388bfd;
    font-weight: 600;
  }}
  button.primary:hover {{ background: #388bfd; }}
  button.danger {{ border-color: #6e3630; color: #ffa198; }}
  .progress-row {{
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 16px;
  }}
  .bar {{
    flex: 1;
    height: 10px;
    border-radius: 999px;
    background: var(--panel);
    border: 1px solid var(--border);
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, var(--accent), var(--green));
    transition: width 0.2s ease;
  }}
  .counter {{ font-weight: 600; font-size: 14px; min-width: 130px; text-align: right; }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
  }}
  .meta-line {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 10px;
  }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: var(--panel-2);
    border: 1px solid var(--border);
  }}
  .badge.done {{ color: var(--green); border-color: #2ea043; background: rgba(63,185,80,0.12); }}
  .prompt-text {{
    font-size: 19px;
    line-height: 1.45;
    padding: 14px 16px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin: 0 0 18px;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 14px;
    margin-bottom: 18px;
  }}
  .side {{
    background: var(--panel-2);
    border: 2px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    transition: border-color 0.15s, box-shadow 0.15s;
  }}
  .side.playing {{ border-color: var(--accent); box-shadow: 0 0 0 1px rgba(88,166,255,0.3); }}
  .side.picked {{ border-color: var(--green); box-shadow: 0 0 0 1px rgba(63,185,80,0.35); }}
  .side-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
  }}
  .side-title {{ font-weight: 700; font-size: 16px; }}
  audio {{ width: 100%; height: 40px; }}
  .choices {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-bottom: 16px;
  }}
  .choice-btn {{
    padding: 12px 10px;
    font-weight: 600;
    text-align: center;
    border-radius: 10px;
  }}
  .choice-btn.active-a {{ background: rgba(63,185,80,0.18); border-color: var(--green); color: #7ee787; }}
  .choice-btn.active-b {{ background: rgba(63,185,80,0.18); border-color: var(--green); color: #7ee787; }}
  .choice-btn.active-tie {{ background: rgba(210,153,34,0.18); border-color: var(--amber); color: #f0c674; }}
  .tags-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-bottom: 16px;
  }}
  .tags-label {{ color: var(--muted); font-size: 13px; margin-right: 4px; }}
  .tag-pill {{
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 13px;
    background: var(--bg);
    border: 1px solid var(--border);
    color: var(--muted);
  }}
  .tag-pill.on {{
    background: rgba(188,140,255,0.16);
    border-color: var(--purple);
    color: #e2c5ff;
  }}
  .nav-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
  }}
  .kbd-help {{
    margin-top: 16px;
    padding: 12px 14px;
    border-radius: 10px;
    background: var(--panel);
    border: 1px solid var(--border);
    color: var(--muted);
    font-size: 13px;
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
  }}
  kbd {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 1px 6px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--text);
    font-size: 12px;
  }}
  .status-msg {{
    margin-top: 10px;
    font-size: 13px;
    color: var(--green);
    min-height: 20px;
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>{esc_title}</h1>
      <div class="sub">Blind naturalness &amp; voice-identity A/B studio &middot; IDs stay hidden until export</div>
    </div>
    <div class="controls-top">
      <button id="btn-jump-unlabeled" type="button">Next unlabeled</button>
      <button id="btn-export" class="primary" type="button">Export preferences.jsonl</button>
      <button id="btn-reset" class="danger" type="button">Clear session</button>
    </div>
  </header>

  <div class="progress-row">
    <div class="bar"><div id="bar-fill" class="bar-fill"></div></div>
    <div id="counter" class="counter">0 / 0 labeled</div>
  </div>

  <div class="card">
    <div class="meta-line">
      <span id="item-pos">Item 1 of 1</span>
      <span id="item-status" class="badge">Unlabeled</span>
    </div>
    <p id="prompt-text" class="prompt-text"></p>

    <div class="grid">
      <div id="side-a" class="side">
        <div class="side-head">
          <span class="side-title">Sample A</span>
          <button id="play-a" type="button">Play A (<kbd>A</kbd>)</button>
        </div>
        <audio id="audio-a" controls preload="auto"></audio>
      </div>
      <div id="side-b" class="side">
        <div class="side-head">
          <span class="side-title">Sample B</span>
          <button id="play-b" type="button">Play B (<kbd>B</kbd>)</button>
        </div>
        <audio id="audio-b" controls preload="auto"></audio>
      </div>
    </div>

    <div class="choices">
      <button id="pick-a" class="choice-btn" type="button"><kbd>1</kbd> A is more natural / real me</button>
      <button id="pick-b" class="choice-btn" type="button"><kbd>2</kbd> B is more natural / real me</button>
      <button id="pick-tie" class="choice-btn" type="button"><kbd>3</kbd> Tie / Both bad</button>
    </div>

    <div class="tags-row" id="tags-row">
      <span class="tags-label">Optional tags:</span>
    </div>

    <div class="nav-row">
      <button id="btn-prev" type="button">&larr; Prev (<kbd>P</kbd>)</button>
      <label style="font-size:13px;color:var(--muted);display:flex;align-items:center;gap:6px;">
        <input id="auto-advance" type="checkbox" checked> Auto-advance after rating
      </label>
      <button id="btn-next" type="button">Next (<kbd>N</kbd>) &rarr;</button>
    </div>
    <div id="status-msg" class="status-msg"></div>
  </div>

  <div class="kbd-help">
    <span><kbd>A</kbd> Play/pause A</span>
    <span><kbd>B</kbd> Play/pause B</span>
    <span><kbd>1</kbd> Pick A</span>
    <span><kbd>2</kbd> Pick B</span>
    <span><kbd>3</kbd> Tie / Both bad</span>
    <span><kbd>N</kbd> / <kbd>&rarr;</kbd> Next</span>
    <span><kbd>P</kbd> / <kbd>&larr;</kbd> Prev</span>
  </div>
</div>

<script>
(() => {{
  const ITEMS = {items_json};
  const HIDDEN_KEY_B64 = "{key_b64}";
  const TAG_LIST = {tags_json};
  const STORAGE_KEY = "yz50_pref_studio_{session_sig}";

  let idx = 0;
  let state = {{}};

  try {{
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) state = JSON.parse(saved);
  }} catch (_e) {{
    state = {{}};
  }}

  const elPos = document.getElementById("item-pos");
  const elStatus = document.getElementById("item-status");
  const elPrompt = document.getElementById("prompt-text");
  const elAudioA = document.getElementById("audio-a");
  const elAudioB = document.getElementById("audio-b");
  const elSideA = document.getElementById("side-a");
  const elSideB = document.getElementById("side-b");
  const elPickA = document.getElementById("pick-a");
  const elPickB = document.getElementById("pick-b");
  const elPickTie = document.getElementById("pick-tie");
  const elTagsRow = document.getElementById("tags-row");
  const elBarFill = document.getElementById("bar-fill");
  const elCounter = document.getElementById("counter");
  const elStatusMsg = document.getElementById("status-msg");
  const elAutoAdvance = document.getElementById("auto-advance");

  function saveState() {{
    try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); }} catch (_e) {{}}
  }}

  function decodeKey() {{
    const bin = atob(HIDDEN_KEY_B64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return JSON.parse(new TextDecoder("utf-8").decode(bytes));
  }}

  function currentRec() {{
    const pid = ITEMS[idx].pair_id;
    if (!state[pid]) state[pid] = {{ choice: null, tags: [] }};
    return state[pid];
  }}

  function stopBoth() {{
    elAudioA.pause();
    elAudioB.pause();
    elSideA.classList.remove("playing");
    elSideB.classList.remove("playing");
  }}

  function togglePlay(side) {{
    const target = side === "A" ? elAudioA : elAudioB;
    const other = side === "A" ? elAudioB : elAudioA;
    other.pause();
    if (target.paused) {{
      target.currentTime = 0;
      target.play().catch(() => {{}});
    }} else {{
      target.pause();
    }}
  }}

  elAudioA.addEventListener("play", () => {{ elAudioB.pause(); elSideA.classList.add("playing"); elSideB.classList.remove("playing"); }});
  elAudioA.addEventListener("pause", () => elSideA.classList.remove("playing"));
  elAudioA.addEventListener("ended", () => elSideA.classList.remove("playing"));
  elAudioB.addEventListener("play", () => {{ elAudioA.pause(); elSideB.classList.add("playing"); elSideA.classList.remove("playing"); }});
  elAudioB.addEventListener("pause", () => elSideB.classList.remove("playing"));
  elAudioB.addEventListener("ended", () => elSideB.classList.remove("playing"));

  function updateProgress() {{
    let labeled = 0;
    for (const it of ITEMS) {{
      if (state[it.pair_id] && state[it.pair_id].choice) labeled++;
    }}
    const pct = ITEMS.length ? Math.round((100 * labeled) / ITEMS.length) : 0;
    elBarFill.style.width = pct + "%";
    elCounter.textContent = labeled + " / " + ITEMS.length + " labeled";
  }}

  function renderTags() {{
    const rec = currentRec();
    elTagsRow.querySelectorAll(".tag-pill").forEach((b) => b.remove());
    for (const tag of TAG_LIST) {{
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tag-pill" + (rec.tags.includes(tag) ? " on" : "");
      btn.textContent = tag;
      btn.addEventListener("click", () => {{
        const i = rec.tags.indexOf(tag);
        if (i >= 0) rec.tags.splice(i, 1);
        else rec.tags.push(tag);
        saveState();
        renderTags();
      }});
      elTagsRow.appendChild(btn);
    }}
  }}

  function render() {{
    if (!ITEMS.length) return;
    stopBoth();
    const it = ITEMS[idx];
    const rec = currentRec();
    elPos.textContent = "Item " + (idx + 1) + " of " + ITEMS.length + " (" + it.pair_id + ")";
    elPrompt.textContent = it.text;
    elAudioA.src = it.src_a;
    elAudioB.src = it.src_b;

    elSideA.classList.toggle("picked", rec.choice === "A");
    elSideB.classList.toggle("picked", rec.choice === "B");
    elPickA.className = "choice-btn" + (rec.choice === "A" ? " active-a" : "");
    elPickB.className = "choice-btn" + (rec.choice === "B" ? " active-b" : "");
    elPickTie.className = "choice-btn" + (rec.choice === "tie" ? " active-tie" : "");

    if (rec.choice) {{
      elStatus.textContent = "Labeled: " + (rec.choice === "tie" ? "Tie / Both bad" : "Sample " + rec.choice);
      elStatus.className = "badge done";
    }} else {{
      elStatus.textContent = "Unlabeled";
      elStatus.className = "badge";
    }}
    renderTags();
    updateProgress();
  }}

  function setChoice(choice) {{
    const rec = currentRec();
    rec.choice = choice;
    saveState();
    render();
    if (elAutoAdvance.checked && idx < ITEMS.length - 1) {{
      setTimeout(() => {{
        if (idx < ITEMS.length - 1) {{ idx++; render(); }}
      }}, 180);
    }}
  }}

  function buildExportLines() {{
    const key = decodeKey();
    const lines = [];
    for (const it of ITEMS) {{
      const rec = state[it.pair_id];
      if (!rec || !rec.choice) continue;
      const meta = key[it.pair_id];
      let row;
      if (rec.choice === "A" || rec.choice === "B") {{
        const win = meta[rec.choice];
        const lose = meta[rec.choice === "A" ? "B" : "A"];
        row = {{
          pair_id: it.pair_id,
          text: it.text,
          winner_id: win.id,
          loser_id: lose.id,
          winner_wav: win.wav,
          loser_wav: lose.wav,
          choice: rec.choice,
          tags: rec.tags || [],
          winner_features: win.features || {{}},
          loser_features: lose.features || {{}}
        }};
      }} else {{
        row = {{
          pair_id: it.pair_id,
          text: it.text,
          winner_id: null,
          loser_id: null,
          winner_wav: null,
          loser_wav: null,
          choice: "tie",
          tags: rec.tags || [],
          winner_features: {{}},
          loser_features: {{}}
        }};
      }}
      lines.push(JSON.stringify(row));
    }}
    return lines;
  }}

  function exportJsonl() {{
    const lines = buildExportLines();
    if (!lines.length) {{
      elStatusMsg.textContent = "Label at least one pair before exporting.";
      return;
    }}
    const content = lines.join("\\n") + "\\n";
    const blob = new Blob([content], {{ type: "application/x-ndjson;charset=utf-8" }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "preferences.jsonl";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    elStatusMsg.textContent = "Exported " + lines.length + " un-blinded records to preferences.jsonl";
  }}

  document.getElementById("play-a").addEventListener("click", () => togglePlay("A"));
  document.getElementById("play-b").addEventListener("click", () => togglePlay("B"));
  elPickA.addEventListener("click", () => setChoice("A"));
  elPickB.addEventListener("click", () => setChoice("B"));
  elPickTie.addEventListener("click", () => setChoice("tie"));
  document.getElementById("btn-prev").addEventListener("click", () => {{ if (idx > 0) {{ idx--; render(); }} }});
  document.getElementById("btn-next").addEventListener("click", () => {{ if (idx < ITEMS.length - 1) {{ idx++; render(); }} }});
  document.getElementById("btn-export").addEventListener("click", exportJsonl);
  document.getElementById("btn-jump-unlabeled").addEventListener("click", () => {{
    for (let k = 1; k <= ITEMS.length; k++) {{
      const j = (idx + k) % ITEMS.length;
      if (!state[ITEMS[j].pair_id] || !state[ITEMS[j].pair_id].choice) {{
        idx = j; render(); return;
      }}
    }}
    elStatusMsg.textContent = "All pairs are labeled!";
  }});
  document.getElementById("btn-reset").addEventListener("click", () => {{
    if (!confirm("Clear all saved ratings in this browser session?")) return;
    state = {{}};
    saveState();
    elStatusMsg.textContent = "Session cleared.";
    render();
  }});

  document.addEventListener("keydown", (e) => {{
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === "1") {{ e.preventDefault(); setChoice("A"); }}
    else if (k === "2") {{ e.preventDefault(); setChoice("B"); }}
    else if (k === "3") {{ e.preventDefault(); setChoice("tie"); }}
    else if (k === "a") {{ e.preventDefault(); togglePlay("A"); }}
    else if (k === "b") {{ e.preventDefault(); togglePlay("B"); }}
    else if (k === "n" || e.key === "ArrowRight") {{ e.preventDefault(); if (idx < ITEMS.length - 1) {{ idx++; render(); }} }}
    else if (k === "p" || e.key === "ArrowLeft") {{ e.preventDefault(); if (idx > 0) {{ idx--; render(); }} }}
  }});

  render();
}})();
</script>
</body>
</html>
"""


def fit_bradley_terry(
    records: list[dict[str, Any]],
    l2: float = 1e-2,
    max_iter: int = 400,
    tol: float = 1e-8,
) -> dict[str, dict[str, float]]:
    """Pure-Python L2-regularized Bradley-Terry MLE -> {model_id: {score, elo}}.

    Maximizes sum_{(w,l)} log sigmoid(s_w - s_l) - 0.5 * l2 * sum_i s_i^2 using
    exact Newton / gradient ascent with zero-mean centering.
    """
    ids_set: set[str] = set()
    decisive: list[tuple[str, str]] = []
    for r in records:
        w, l = r.get("winner_id"), r.get("loser_id")
        if w and l and w != l:
            ids_set.add(str(w))
            ids_set.add(str(l))
            decisive.append((str(w), str(l)))
    ids = sorted(ids_set)
    if not ids:
        return {}
    idx_of = {m: i for i, m in enumerate(ids)}
    n = len(ids)
    s = [0.0] * n

    # Pairwise win counts
    pair_counts: dict[tuple[int, int], int] = collections.Counter(
        (idx_of[w], idx_of[l]) for w, l in decisive
    )

    for _ in range(max_iter):
        grad = [-l2 * x for x in s]
        hess_diag = [l2] * n
        for (i, j), cnt in pair_counts.items():
            diff = max(-30.0, min(30.0, s[i] - s[j]))
            p = 1.0 / (1.0 + math.exp(-diff))
            grad[i] += cnt * (1.0 - p)
            grad[j] -= cnt * (1.0 - p)
            w = cnt * p * (1.0 - p)
            hess_diag[i] += w
            hess_diag[j] += w
        max_step = 0.0
        for i in range(n):
            step = grad[i] / max(hess_diag[i], 1e-9)
            s[i] += 0.5 * step
            max_step = max(max_step, abs(step))
        mean_s = sum(s) / n
        s = [x - mean_s for x in s]
        if max_step < tol:
            break

    scale = 400.0 / math.log(10.0)
    return {
        m: {"score": round(s[i], 4), "elo": round(1500.0 + scale * s[i], 1)}
        for i, m in enumerate(ids)
    }


def summarize_preferences(path: str) -> dict[str, Any]:
    """Compute win-rates, pairwise head-to-head, Bradley-Terry/Elo, and tag breakdown."""
    records = _load_json_or_jsonl(path)
    if not isinstance(records, list):
        raise ValueError("preferences.jsonl must contain JSON lines or a JSON list")

    wins: collections.Counter[str] = collections.Counter()
    losses: collections.Counter[str] = collections.Counter()
    h2h: dict[tuple[str, str], int] = collections.Counter()
    tags_total: collections.Counter[str] = collections.Counter()
    tags_by_winner: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    ties = 0
    decisive = 0

    for r in records:
        if not isinstance(r, dict):
            continue
        tags = r.get("tags") or []
        for t in tags:
            tags_total[str(t)] += 1
        w, l = r.get("winner_id"), r.get("loser_id")
        if r.get("choice") == "tie" or not w or not l:
            ties += 1
            continue
        w, l = str(w), str(l)
        decisive += 1
        wins[w] += 1
        losses[l] += 1
        h2h[(w, l)] += 1
        for t in tags:
            tags_by_winner[w][str(t)] += 1

    models = sorted(set(wins) | set(losses))
    bt = fit_bradley_terry(records)
    leaderboard = []
    for m in models:
        w, l = wins[m], losses[m]
        tot = w + l
        leaderboard.append({
            "model_id": m,
            "wins": w,
            "losses": l,
            "total": tot,
            "win_rate": round(w / tot, 4) if tot else 0.0,
            "bt_score": bt.get(m, {}).get("score", 0.0),
            "elo": bt.get(m, {}).get("elo", 1500.0),
        })
    leaderboard.sort(key=lambda r: (-r["elo"], -r["win_rate"], r["model_id"]))

    return {
        "total_records": len(records),
        "decisive": decisive,
        "ties": ties,
        "leaderboard": leaderboard,
        "head_to_head": {f"{a} > {b}": cnt for (a, b), cnt in sorted(h2h.items())},
        "tags_total": dict(tags_total.most_common()),
        "tags_by_winner": {m: dict(c.most_common()) for m, c in sorted(tags_by_winner.items())},
    }


def format_summary(summary: dict[str, Any]) -> str:
    lines = [
        f"Preferences Summary: {summary['total_records']} total | {summary['decisive']} decisive | {summary['ties']} ties",
        "",
        "| Model | Elo | BT Score | Wins | Losses | Win Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["leaderboard"]:
        lines.append(
            f"| {row['model_id']} | {row['elo']:.1f} | {row['bt_score']:+.3f} | "
            f"{row['wins']} | {row['losses']} | {row['win_rate']:.1%} |"
        )
    if summary["head_to_head"]:
        lines.append("")
        lines.append("Head-to-head:")
        for k, v in summary["head_to_head"].items():
            lines.append(f"  - {k}: {v}")
    if summary["tags_total"]:
        lines.append("")
        lines.append("Tag breakdown:")
        for tag, cnt in summary["tags_total"].items():
            lines.append(f"  - {tag}: {cnt}")
        if summary["tags_by_winner"]:
            lines.append("Tags by winner:")
            for m, tc in summary["tags_by_winner"].items():
                parts = ", ".join(f"{k}={v}" for k, v in tc.items())
                lines.append(f"  - {m}: {parts}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summarize", metavar="PREFS_JSONL", help="Summarize an exported preferences.jsonl file")
    ap.add_argument("--json", action="store_true", help="With --summarize, print JSON instead of markdown table")
    ap.add_argument("--dir_a", help="First directory of candidate WAVs")
    ap.add_argument("--dir_b", help="Second directory of candidate WAVs")
    ap.add_argument("--label_a", help="Hidden model/candidate ID for --dir_a (default: dir basename)")
    ap.add_argument("--label_b", help="Hidden model/candidate ID for --dir_b (default: dir basename)")
    ap.add_argument("--texts", help="Optional JSON/JSONL/TXT mapping filename stem -> prompt text")
    ap.add_argument("--features_a", help="Optional JSON/JSONL feature map for --dir_a")
    ap.add_argument("--features_b", help="Optional JSON/JSONL feature map for --dir_b")
    ap.add_argument("--match_by", default="stem", choices=["stem", "index"], help="How to pair --dir_a and --dir_b")
    ap.add_argument("--manifest", help="Rollout manifest JSONL with multiple candidates/seeds per prompt")
    ap.add_argument("--max_pairs_per_prompt", type=int, default=3, help="Cap pairs generated per prompt from --manifest")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic seed for blind A/B side shuffling")
    ap.add_argument("--shuffle_order", action="store_true", help="Also shuffle item presentation order")
    ap.add_argument("--relative", action="store_true", help="Reference WAVs via relative paths instead of base64 embedding")
    ap.add_argument("--title", default="yz50-tts Blind A/B Preference Studio", help="HTML page title")
    ap.add_argument("--out", default="pref_studio.html", help="Output standalone HTML path")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.summarize:
        summary = summarize_preferences(args.summarize)
        if args.json:
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            print(format_summary(summary))
        return 0

    if args.manifest:
        pairs = pairs_from_manifest(args.manifest, max_pairs_per_prompt=args.max_pairs_per_prompt, seed=args.seed)
    elif args.dir_a and args.dir_b:
        pairs = pairs_from_dirs(
            args.dir_a,
            args.dir_b,
            label_a=args.label_a,
            label_b=args.label_b,
            texts=load_text_map(args.texts),
            features_a=load_feature_map(args.features_a),
            features_b=load_feature_map(args.features_b),
            match_by=args.match_by,
        )
    else:
        raise SystemExit("Provide either --summarize PREFS_JSONL, --manifest FILE, or both --dir_a and --dir_b")

    blinded = blind_shuffle_pairs(pairs, seed=args.seed, shuffle_order=args.shuffle_order)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html_text = build_html(blinded, str(out_path), embed=not args.relative, title=args.title)
    out_path.write_text(html_text, encoding="utf-8")
    print(f"Wrote {out_path} ({len(blinded)} blind pairs, seed={args.seed}, embed={not args.relative})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
