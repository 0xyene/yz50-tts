"""v4 Post-Training Engine for ARFlowTTS and F5AlignedFlowTTS (AudioVAE2 25Hzx64 & Mel).

Implements the full 4-stage naturalness-first post-training pipeline with Colab-resumable
checkpoints, zero-init LoRA adapters, EMA starting weights, foundation replay mixing,
velocity-preservation regularization, early-stop/auto-abort rollback, RFT, DiffusionNFT,
and Flow-DPO:

  Stage 1 (`--stage anneal`):      Clean Expressive Mid-Training / Cosine or WSD Annealing
  Stage 2 (`--stage voice_lock`):  Consistency Voice-Lock SFT (EMA start, 45% replay,
                                   w_vel=0.5 velocity preservation, AutoAbortMonitor)
  Stage 3 (`--stage short_sft`):   Short-Utterance SFT (1-3 word clips <=1.6s mixed 50/50
                                   with full sentences at low LR for 500-1000 steps)
  Stage 4A (`--stage rft`):        Iterative Best-of-N Rejection Sampling FT using exp/reward.py
  Stage 4B (`--stage nft|dpo`):    DiffusionNFT (negative-aware forward velocity FT) and
                                   Flow-DPO (flow-matching MSE preference optimization +
                                   optional ARFlowTTS stop-head DPO)

CLI examples:
  python3 exp/posttrain_v4.py --stage voice_lock --ckpt runs/v4/ar_vae2.pt \
      --target_data data/alperen_vae2 --replay_data data/foundation_vae2 --out runs/pt_s2
  python3 exp/posttrain_v4.py --stage dpo --ckpt runs/pt_s2/voice_lock.pt \
      --pref_manifest data/prefs.jsonl --out runs/pt_dpo
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import glob
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    import lab
    import reward as R
    import v4_models as V
    from lab_v4_codec import EMA, FEATS, is_mel, wsd_factor
except ImportError:
    from exp import lab, reward as R, v4_models as V  # type: ignore
    from exp.lab_v4_codec import EMA, FEATS, is_mel, wsd_factor  # type: ignore


def _is_ar_flow(model: nn.Module) -> bool:
    return isinstance(model, V.ARFlowTTS) or getattr(getattr(model, "c", None), "kind", None) == "ar_flow"


def _is_dit_flow(model: nn.Module) -> bool:
    return isinstance(model, V.MMDiTFlowTTS) or getattr(getattr(model, "c", None), "kind", None) in ("mmdit_flow", "f5_flow")


# ==================================================================== Zero-init LoRA
LORA_TARGET_ALIASES: Dict[str, Tuple[str, ...]] = {
    "qkv": ("wq", "wk", "wv", "qkv"),
    "proj": ("wo", "proj", "pw_in", "pw_out"),
    "w1": ("w_gate", "w1"),
    "w2": ("w_down", "w2"),
    "w3": ("w_up", "w3"),
}

DEFAULT_LORA_TARGETS: Tuple[str, ...] = ("qkv", "proj", "w1", "w2", "w3", "flow_head")


class ZeroInitLoRALinear(nn.Module):
    """Bit-exact zero-initialized LoRA wrapper around any nn.Linear.

    Because `lora_B` starts at exact zero, `forward(x) == base(x)` bit-for-bit at step 0,
    while `lora_B` receives non-zero gradient immediately on step 1 and `lora_A` receives
    non-zero gradient from step 2 onward (after the first update to `lora_B`).
    """

    def __init__(
        self,
        base: nn.Linear,
        r: int = 32,
        alpha: Optional[float] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"ZeroInitLoRALinear expects nn.Linear, got {type(base).__name__}")
        if r < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {r}")
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = int(r)
        self.alpha = float(r) if alpha is None else float(alpha)
        self.scale = self.alpha / float(self.r)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        dtype = base.weight.dtype
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features, dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r, dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        h = self.dropout(x)
        a = self.lora_A.to(h.dtype)
        b = self.lora_B.to(h.dtype)
        delta = F.linear(F.linear(h, a), b) * self.scale
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scale
        return (self.base.weight.float() + delta).to(self.base.weight.dtype)


def _matches_lora_target(full_name: str, leaf_name: str, targets: Sequence[str]) -> bool:
    for t in targets:
        t_low = t.strip().lower()
        if t_low in ("flow_head", "flowhead", "head"):
            if full_name.startswith("head.") or full_name.startswith("final.") or full_name == "final.out":
                return True
        if t_low in LORA_TARGET_ALIASES:
            if leaf_name in LORA_TARGET_ALIASES[t_low]:
                return True
        elif leaf_name == t or full_name == t or full_name.endswith("." + t):
            return True
    return False


def attach_lora(
    model: nn.Module,
    r: int = 32,
    alpha: Optional[float] = None,
    targets: Sequence[str] = DEFAULT_LORA_TARGETS,
    dropout: float = 0.0,
    freeze_base: bool = True,
) -> List[str]:
    """Wrap matching nn.Linear layers in-place with ZeroInitLoRALinear.

    Returns sorted list of wrapped module paths.
    """
    if freeze_base:
        for p in model.parameters():
            p.requires_grad_(False)

    to_wrap: List[Tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, mod in list(model.named_modules()):
        if isinstance(mod, ZeroInitLoRALinear):
            continue
        if not isinstance(mod, nn.Linear):
            continue
        if full_name.endswith(".base"):
            continue
        parts = full_name.split(".")
        leaf = parts[-1]
        if _matches_lora_target(full_name, leaf, targets):
            parent = model
            for p_name in parts[:-1]:
                parent = getattr(parent, p_name)
            if isinstance(parent, ZeroInitLoRALinear):
                continue
            to_wrap.append((parent, leaf, full_name, mod))

    wrapped: List[str] = []
    for parent, leaf, full_name, lin in to_wrap:
        adapter = ZeroInitLoRALinear(lin, r=r, alpha=alpha, dropout=dropout)
        if freeze_base:
            for p in adapter.base.parameters():
                p.requires_grad_(False)
        adapter.lora_A.requires_grad_(True)
        adapter.lora_B.requires_grad_(True)
        setattr(parent, leaf, adapter)
        wrapped.append(full_name)

    return sorted(wrapped)


def merge_lora(model: nn.Module) -> int:
    """Fold all ZeroInitLoRALinear adapters back into plain nn.Linear modules in-place."""
    count = 0
    for full_name, mod in list(model.named_modules()):
        if isinstance(mod, ZeroInitLoRALinear):
            parts = full_name.split(".")
            parent = model
            for p_name in parts[:-1]:
                parent = getattr(parent, p_name)
            with torch.no_grad():
                mod.base.weight.copy_(mod.merged_weight())
            setattr(parent, parts[-1], mod.base)
            count += 1
    return count


def export_merged_state_dict(model: nn.Module, dtype: Optional[torch.dtype] = None) -> Dict[str, torch.Tensor]:
    """Return a plain v4_models-compatible state_dict with any LoRA adapters folded in
    (without mutating the live training model)."""
    lora_prefixes = {
        name: mod for name, mod in model.named_modules() if isinstance(mod, ZeroInitLoRALinear)
    }
    raw = model.state_dict()
    out: Dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        matched = False
        for pref, mod in lora_prefixes.items():
            if k == f"{pref}.base.weight":
                w = mod.merged_weight().detach().clone()
                out[f"{pref}.weight"] = w.to(dtype) if (dtype is not None and w.is_floating_point()) else w
                matched = True
                break
            if k == f"{pref}.base.bias":
                b = v.detach().clone()
                out[f"{pref}.bias"] = b.to(dtype) if (dtype is not None and b.is_floating_point()) else b
                matched = True
                break
            if k in (f"{pref}.lora_A", f"{pref}.lora_B"):
                matched = True
                break
        if not matched:
            t = v.detach().clone()
            out[k] = t.to(dtype) if (dtype is not None and t.is_floating_point()) else t
    return out


# ==================================================================== Checkpoints & EMA
def load_v4_checkpoint(
    path: str,
    device: Union[str, torch.device] = "cpu",
    prefer_ema: bool = True,
) -> Tuple[nn.Module, V.ModelConfig, Optional[Tuple[torch.Tensor, torch.Tensor]], Dict[str, Any]]:
    """Load an exp/lab_v4_codec.py final, milestone, or resume checkpoint.

    When `prefer_ema=True` (default for Stage 2+ post-training), extracts `ck['ema']`
    if present (as in `*_resume.pt`), otherwise loads `ck['model']` (which already holds
    EMA weights in final/milestone checkpoints).
    """
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg_dict = ck["cfg"] if "cfg" in ck else ck["setup"]["cfg"]
    cfg = V.config_from_dict(cfg_dict)
    kind = ck.get("kind", cfg.kind)
    model = V.MODELS[kind](cfg).to(device)

    base_sd = ck.get("model", {})
    ema_sd = ck.get("ema") if prefer_ema else None
    merged_sd: Dict[str, torch.Tensor] = {}
    for k, v in base_sd.items():
        merged_sd[k] = v.float() if torch.is_tensor(v) and v.is_floating_point() else v
    if isinstance(ema_sd, Mapping) and len(ema_sd) > 0:
        for k, v in ema_sd.items():
            if k in merged_sd or k in model.state_dict():
                merged_sd[k] = v.float() if torch.is_tensor(v) and v.is_floating_point() else v

    model.load_state_dict(merged_sd, strict=True)
    mel_norm = ck.get("mel_norm")
    norm_t = None
    if mel_norm is not None:
        norm_t = (
            torch.tensor(mel_norm["mean"], dtype=torch.float32),
            torch.tensor(mel_norm["std"], dtype=torch.float32),
        )
    return model, cfg, norm_t, ck


def clone_frozen_ref(model: nn.Module) -> nn.Module:
    """Create a frozen fp32 eval deep-copy of `model` for velocity preservation / DPO / NFT."""
    ref = copy.deepcopy(model)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def lr_factor(step: int, total: int, warmup: int = 50, schedule: str = "cosine", min_lr_frac: float = 0.1) -> float:
    """Cosine or WSD learning-rate multiplier in [min_lr_frac, 1.0]."""
    if total <= 0:
        return 1.0
    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    if schedule == "wsd":
        return float(wsd_factor(step, total, warmup, decay_frac=0.25, min_frac=min_lr_frac))
    # Cosine decay after warmup
    denom = max(1, total - warmup)
    p = min(1.0, max(0.0, float(step - warmup) / float(denom)))
    return float(min_lr_frac + 0.5 * (1.0 - min_lr_frac) * (1.0 + math.cos(math.pi * p)))


# ==================================================================== Replay Mixer & Auto-Abort
class ReplayBatchMixer:
    """Samples batches mixing `target_items` and `replay_items` at an exact `replay_frac`.

    Uses error-diffused fractional quotas across batches so realized `replay_frac` stays
    accurate even for small batch sizes, and tags each item with `is_replay: bool`.
    """

    def __init__(
        self,
        target_items: Sequence[Mapping[str, Any]],
        replay_items: Optional[Sequence[Mapping[str, Any]]] = None,
        *,
        replay_frac: float = 0.45,
        batch_size: int = 8,
        seed: int = 1337,
    ):
        if len(target_items) == 0:
            raise ValueError("ReplayBatchMixer requires non-empty target_items")
        if replay_frac < 0.0 or replay_frac >= 1.0:
            raise ValueError(f"replay_frac must be in [0, 1), got {replay_frac}")
        if replay_frac > 0.0 and (replay_items is None or len(replay_items) == 0):
            raise ValueError("replay_frac > 0 requires non-empty replay_items")

        self.target_items = list(target_items)
        self.replay_items = list(replay_items) if replay_items else []
        self.replay_frac = float(replay_frac)
        self.batch_size = max(1, int(batch_size))
        self.rng = np.random.default_rng(seed)

        self._t_order: np.ndarray = np.array([], dtype=np.int64)
        self._t_ptr: int = 0
        self._r_order: np.ndarray = np.array([], dtype=np.int64)
        self._r_ptr: int = 0
        self._debt: float = 0.0
        self.n_target_drawn: int = 0
        self.n_replay_drawn: int = 0

    def _draw_from(self, pool: List[Mapping[str, Any]], is_replay: bool, k: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for _ in range(k):
            if is_replay:
                if self._r_ptr >= len(self._r_order):
                    self._r_order = self.rng.permutation(len(pool))
                    self._r_ptr = 0
                idx = int(self._r_order[self._r_ptr])
                self._r_ptr += 1
            else:
                if self._t_ptr >= len(self._t_order):
                    self._t_order = self.rng.permutation(len(pool))
                    self._t_ptr = 0
                idx = int(self._t_order[self._t_ptr])
                self._t_ptr += 1
            item = dict(pool[idx])
            item["is_replay"] = is_replay
            out.append(item)
        return out

    def next_items(self) -> List[Dict[str, Any]]:
        if self.replay_frac <= 0.0 or not self.replay_items:
            n_replay = 0
        else:
            want = self.replay_frac * self.batch_size + self._debt
            n_replay = int(round(want))
            n_replay = max(0, min(self.batch_size, n_replay))
            self._debt = want - n_replay
        n_target = self.batch_size - n_replay

        items = self._draw_from(self.target_items, False, n_target)
        if n_replay > 0:
            items.extend(self._draw_from(self.replay_items, True, n_replay))
        self.n_target_drawn += n_target
        self.n_replay_drawn += n_replay
        return items

    @property
    def realized_replay_frac(self) -> float:
        total = self.n_target_drawn + self.n_replay_drawn
        return float(self.n_replay_drawn) / float(total) if total > 0 else 0.0


class AutoAbortMonitor:
    """Tracks validation loss (and optional timbre_z / CER) and triggers early stop + best-state rollback."""

    def __init__(
        self,
        patience: int = 3,
        max_val_regression: float = 0.15,
        min_delta: float = 1e-4,
        max_timbre_z: Optional[float] = None,
        max_cer: Optional[float] = None,
    ):
        self.patience = max(1, int(patience))
        self.max_val_regression = float(max_val_regression)
        self.min_delta = float(min_delta)
        self.max_timbre_z = max_timbre_z
        self.max_cer = max_cer

        self.best_val: float = math.inf
        self.best_step: int = -1
        self.bad_evals: int = 0
        self.best_model_state: Optional[Dict[str, torch.Tensor]] = None
        self.best_ema_state: Optional[Dict[str, torch.Tensor]] = None
        self.aborted: bool = False
        self.abort_reason: str = ""

    def update(
        self,
        step: int,
        val_metric: float,
        *,
        model: Optional[nn.Module] = None,
        ema: Optional[EMA] = None,
        val_timbre_z: Optional[float] = None,
        val_cer: Optional[float] = None,
    ) -> Tuple[bool, str]:
        v = float(val_metric)
        if not math.isfinite(v):
            self.aborted = True
            self.abort_reason = "non_finite_val"
            return True, self.abort_reason

        if v < self.best_val - self.min_delta:
            self.best_val = v
            self.best_step = int(step)
            self.bad_evals = 0
            if model is not None:
                self.best_model_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            if ema is not None:
                self.best_ema_state = {k: t.detach().cpu().clone() for k, t in ema.shadow.items()}
        else:
            self.bad_evals += 1

        if self.best_val < math.inf and (v - self.best_val) > self.max_val_regression:
            self.aborted = True
            self.abort_reason = f"val_regression:{v - self.best_val:.4f}>{self.max_val_regression:.4f}"
            return True, self.abort_reason

        if val_timbre_z is not None and self.max_timbre_z is not None and float(val_timbre_z) > self.max_timbre_z:
            self.aborted = True
            self.abort_reason = f"timbre_z_exceeded:{float(val_timbre_z):.3f}>{self.max_timbre_z:.3f}"
            return True, self.abort_reason

        if val_cer is not None and self.max_cer is not None and float(val_cer) > self.max_cer:
            self.aborted = True
            self.abort_reason = f"cer_exceeded:{float(val_cer):.4f}>{self.max_cer:.4f}"
            return True, self.abort_reason

        if self.bad_evals >= self.patience:
            self.aborted = True
            self.abort_reason = f"patience_exceeded:{self.bad_evals}/{self.patience}"
            return True, self.abort_reason

        return False, "ok"

    def restore_best(self, model: nn.Module, ema: Optional[EMA] = None) -> bool:
        if self.best_model_state is None:
            return False
        dev = next(model.parameters()).device
        model.load_state_dict({k: t.to(dev) for k, t in self.best_model_state.items()}, strict=True)
        if ema is not None and self.best_ema_state is not None:
            ema.shadow = {k: t.to(dev) for k, t in self.best_ema_state.items()}
        return True


# ==================================================================== Dataset loading & collation
def _load_feat_array(path_or_arr: Any) -> np.ndarray:
    if isinstance(path_or_arr, np.ndarray):
        return path_or_arr.astype(np.float32)
    if torch.is_tensor(path_or_arr):
        return path_or_arr.detach().cpu().float().numpy()
    p = str(path_or_arr)
    if p.endswith(".pt") or p.endswith(".pth"):
        obj = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(obj, Mapping):
            obj = obj.get("feat", obj.get("latent", obj.get("mel")))
        return obj.detach().cpu().float().numpy() if torch.is_tensor(obj) else np.asarray(obj, dtype=np.float32)
    if p.endswith(".npz"):
        with np.load(p) as z:
            key = "feat" if "feat" in z.files else z.files[0]
            return z[key].astype(np.float32)
    return np.load(p).astype(np.float32)


def _encode_item_text(item: Mapping[str, Any]) -> np.ndarray:
    if "text_ids" in item and item["text_ids"] is not None:
        arr = item["text_ids"]
        if torch.is_tensor(arr):
            return arr.detach().cpu().numpy().astype(np.int64)
        return np.asarray(arr, dtype=np.int64)
    text = str(item.get("text", item.get("ref_text", "")))
    ids = lab.encode_text(text)
    if not ids:
        ids = [lab.CHAR_BASE]
    return np.asarray(ids, dtype=np.int64)


def load_samples_from_paths(
    paths: Sequence[str],
    *,
    default_speaker: int = lab.ME,
    fps: float = 25.0,
    max_seconds: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Load training samples from `.npz` shards (lab_v4_codec format), directories of `.npz`
    shards, or `.jsonl` manifests."""
    samples: List[Dict[str, Any]] = []
    expanded: List[str] = []
    for p in paths:
        p = os.path.expanduser(p)
        if os.path.isdir(p):
            expanded.extend(sorted(f for f in glob.glob(os.path.join(p, "*.npz")) if not f.endswith(".part.npz")))
        else:
            expanded.append(p)

    for p in expanded:
        if p.endswith(".npz"):
            with np.load(p) as z:
                feat = z["feat"]
                lens = z["lens"].astype(np.int64)
                text = z["text"].astype(np.int64)
                tlens = z["text_lens"].astype(np.int64)
                spks = z["speaker"].astype(np.int64)
                f_off = np.concatenate([[0], np.cumsum(lens)])
                t_off = np.concatenate([[0], np.cumsum(tlens)])
                for i in range(len(lens)):
                    dur_s = float(lens[i]) / max(fps, 1e-6)
                    if max_seconds is not None and dur_s > max_seconds:
                        continue
                    samples.append(dict(
                        text_ids=text[t_off[i]:t_off[i + 1]].copy(),
                        feat=feat[f_off[i]:f_off[i + 1]].copy(),
                        speaker=int(spks[i]),
                        dur_s=dur_s,
                    ))
        elif p.endswith(".jsonl") or p.endswith(".json"):
            with open(p, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    fp = rec.get("feat_path", rec.get("latent_path", rec.get("mel_path")))
                    arr = _load_feat_array(rec["feat"] if "feat" in rec else fp)
                    dur_s = float(rec.get("dur_s", len(arr) / max(fps, 1e-6)))
                    if max_seconds is not None and dur_s > max_seconds:
                        continue
                    samples.append(dict(
                        text=rec.get("text", ""),
                        text_ids=_encode_item_text(rec),
                        feat=arr,
                        speaker=int(rec.get("speaker", default_speaker)),
                        dur_s=dur_s,
                    ))
        else:
            raise ValueError(f"Unsupported data path format: {p}")
    return samples


def load_pref_pairs_from_manifest(
    path: str,
    *,
    default_speaker: int = lab.ME,
) -> List[Dict[str, Any]]:
    """Load `(y+, y-)` latent preference pairs from a JSONL manifest."""
    pairs: List[Dict[str, Any]] = []
    with open(os.path.expanduser(path), "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if str(rec.get("choice", "")).lower() in ("tie", "both_bad", "skip"):
                continue
            pos_src = rec.get("pos_feat", rec.get("winner_feat", rec.get("winner_path")))
            neg_src = rec.get("neg_feat", rec.get("loser_feat", rec.get("loser_path")))
            if pos_src is None and isinstance(rec.get("winner"), Mapping):
                w = rec["winner"]
                pos_src = w.get("feat", w.get("feat_path", w.get("latent_path")))
            if neg_src is None and isinstance(rec.get("loser"), Mapping):
                l = rec["loser"]
                neg_src = l.get("feat", l.get("feat_path", l.get("latent_path")))
            if pos_src is None or neg_src is None:
                continue
            pairs.append(dict(
                text=rec.get("text", ""),
                text_ids=_encode_item_text(rec),
                pos_feat=_load_feat_array(pos_src),
                neg_feat=_load_feat_array(neg_src),
                speaker=int(rec.get("speaker", default_speaker)),
            ))
    return pairs


def collate_samples(
    items: Sequence[Mapping[str, Any]],
    device: Union[str, torch.device],
    norm: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    """Collate sample dicts into padded tensors matching ARFlowTTS & F5AlignedFlowTTS."""
    B = len(items)
    t_list = [_encode_item_text(it) for it in items]
    f_list = [_load_feat_array(it["feat"]) for it in items]
    L = max(len(t) for t in t_list)
    T = max(len(f) for f in f_list)
    M = f_list[0].shape[-1]

    text = torch.zeros(B, L, dtype=torch.long)
    tlen = torch.tensor([len(t) for t in t_list], dtype=torch.long)
    flen = torch.tensor([len(f) for f in f_list], dtype=torch.long)
    mel = torch.zeros(B, T, M, dtype=torch.float32)
    spk = torch.tensor([int(it.get("speaker", lab.ME)) for it in items], dtype=torch.long)
    is_replay = torch.tensor([bool(it.get("is_replay", False)) for it in items], dtype=torch.bool)

    mean_t = norm[0].detach().cpu().float() if norm is not None else None
    std_t = norm[1].detach().cpu().float() if norm is not None else None

    for b, (t_arr, f_arr) in enumerate(zip(t_list, f_list)):
        text[b, :len(t_arr)] = torch.from_numpy(t_arr)
        ft = torch.from_numpy(f_arr).float()
        if mean_t is not None and std_t is not None:
            ft = (ft - mean_t) / std_t.clamp(min=1e-6)
        mel[b, :len(f_arr)] = ft

    text_mask = V.lengths_to_mask(tlen, L)
    mel_mask = V.lengths_to_mask(flen, T)
    mel = mel * mel_mask[..., None].float()

    return dict(
        text=text.to(device),
        text_mask=text_mask.to(device),
        mel=mel.to(device),
        mel_mask=mel_mask.to(device),
        speaker=spk.to(device),
        is_replay=is_replay.to(device),
    )


def collate_pref_pairs(
    pairs: Sequence[Mapping[str, Any]],
    device: Union[str, torch.device],
    norm: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Collate preference pair dicts into aligned `(pos_batch, neg_batch)`."""
    pos_items, neg_items = [], []
    for p in pairs:
        if "winner" in p and isinstance(p["winner"], Mapping) and "loser" in p and isinstance(p["loser"], Mapping):
            w, l = p["winner"], p["loser"]
            t_ids = _encode_item_text(w if ("text_ids" in w or "text" in w) else p)
            spk = int(w.get("speaker", p.get("speaker", lab.ME)))
            pos_feat = w.get("feat", w.get("feat_path", w.get("latent_path")))
            neg_feat = l.get("feat", l.get("feat_path", l.get("latent_path")))
        else:
            t_ids = _encode_item_text(p)
            spk = int(p.get("speaker", lab.ME))
            pos_feat = p["pos_feat"]
            neg_feat = p["neg_feat"]
        pos_items.append(dict(text_ids=t_ids, feat=pos_feat, speaker=spk))
        neg_items.append(dict(text_ids=t_ids, feat=neg_feat, speaker=spk))
    return collate_samples(pos_items, device, norm=norm), collate_samples(neg_items, device, norm=norm)


def slice_batch(batch: Mapping[str, torch.Tensor], mask: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Slice all batch tensors by a boolean mask (B,)."""
    return {k: v[mask] for k, v in batch.items() if torch.is_tensor(v) and v.shape[0] == mask.shape[0]}


# ==================================================================== Unified Flow Velocity & Losses
@dataclass
class FlowPred:
    v: torch.Tensor
    u: torch.Tensor
    mask: torch.Tensor
    per_utt_mse: torch.Tensor
    per_utt_stop: Optional[torch.Tensor]
    t: torch.Tensor
    x0: torch.Tensor


def _fit_noise_to_frames(
    x0: Optional[torch.Tensor],
    B: int,
    T_need: int,
    M: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: Optional[torch.Generator],
) -> torch.Tensor:
    if x0 is None:
        return torch.randn(B, T_need, M, device=device, dtype=dtype, generator=generator)
    if x0.dim() == 4:
        x0 = x0.reshape(B, -1, M)
    x0 = x0.to(device=device, dtype=dtype)
    if x0.shape[1] >= T_need:
        return x0[:, :T_need, :]
    extra = torch.randn(B, T_need - x0.shape[1], M, device=device, dtype=dtype, generator=generator)
    return torch.cat([x0, extra], dim=1)


def compute_flow_predictions(
    model: nn.Module,
    batch: Mapping[str, torch.Tensor],
    *,
    t: Optional[torch.Tensor] = None,
    x0: Optional[torch.Tensor] = None,
    span_mask: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    include_stop: bool = False,
) -> FlowPred:
    """Compute flow velocity predictions `v`, OT targets `u`, validity masks, and per-utterance MSE
    deterministically (no CFG dropout) for BOTH ARFlowTTS and F5AlignedFlowTTS / MMDiTFlowTTS.
    """
    text = batch["text"]
    text_mask = batch["text_mask"]
    mel = batch["mel"]
    mel_mask = batch["mel_mask"]
    speaker = batch["speaker"]
    B, T, M = mel.shape
    dev = mel.device

    if _is_ar_flow(model):
        P = model.c.patch
        H, H_mask = model.text_enc(text, text_mask, drop=None)
        X, fmask = model.patchify(mel, mel_mask)  # (B, n, P*M), (B, n, P)
        n = X.shape[1]
        pmask = fmask.any(-1)
        h = model.backbone_states(model.embed_inputs(X[:, :-1], bos=True), H, H_mask, speaker)
        prev = torch.cat([torch.zeros_like(X[:, :1]), X[:, :-1]], 1)

        x1 = X.view(B, n, P, M)
        pv = prev.view(B, n, P, M)
        if t is None:
            t_utt = model.fm.sample_t(B, dev, generator=generator)
            t_pn = t_utt[:, None].expand(B, n).contiguous()
        elif t.dim() == 1:
            t_pn = t.to(dev)[:, None].expand(B, n).contiguous()
        else:
            t_pn = t.to(dev)[:, :n].contiguous()

        x0_frames = _fit_noise_to_frames(x0, B, n * P, M, dev, mel.dtype, generator)
        x0_pn = x0_frames.view(B, n, P, M)

        xt, u = model.fm.path(x1.reshape(B * n, P, M), t_pn.reshape(B * n), x0=x0_pn.reshape(B * n, P, M))
        v = model.head(xt, t_pn.reshape(B * n), h.reshape(B * n, -1), pv.reshape(B * n, P, M), d=None)
        v = v.view(B, n, P, M)
        u = u.view(B, n, P, M)
        mask = fmask[..., None].float()

        sq = ((v.float() - u.float()) ** 2) * mask
        per_utt_mse = sq.sum(dim=(1, 2, 3)) / (mask.sum(dim=(1, 2, 3)) * M).clamp(min=1.0)

        per_utt_stop = None
        if include_stop:
            last = (pmask.sum(1) - 1).clamp(min=0)
            stop_tgt = F.one_hot(last, n).float()
            stop_logit = model.stop(h).squeeze(-1).float()
            pos_w = torch.tensor(model.c.stop_pos_weight, device=dev, dtype=torch.float32)
            bce = F.binary_cross_entropy_with_logits(
                stop_logit, stop_tgt, pos_weight=pos_w, reduction="none"
            ) * pmask.float()
            per_utt_stop = bce.sum(dim=1) / pmask.float().sum(dim=1).clamp(min=1.0)

        return FlowPred(v=v, u=u, mask=mask, per_utt_mse=per_utt_mse, per_utt_stop=per_utt_stop, t=t_pn, x0=x0_frames)

    if _is_dit_flow(model):
        H, H_mask = model.text_enc(text, text_mask)
        d_dur = model.dur(H[:, 1:], text_mask.to(H.dtype))
        txt = model.frame_text(H, d_dur, text_mask, mel_mask, drop=None)
        span = mel_mask if span_mask is None else (span_mask & mel_mask)
        keep = mel_mask & ~span
        cond_mel = mel * keep[..., None].to(mel.dtype)

        t_utt = model.fm.sample_t(B, dev, generator=generator) if t is None else t.to(dev).reshape(B)
        x0_frames = _fit_noise_to_frames(x0, B, T, M, dev, mel.dtype, generator)
        xt, u = model.fm.path(mel, t_utt, x0=x0_frames)
        v = model.velocity(xt, cond_mel, keep, t_utt, H, H_mask, mel_mask, speaker, txt, None)
        mask = span[..., None].float()

        sq = ((v.float() - u.float()) ** 2) * mask
        per_utt_mse = sq.sum(dim=(1, 2)) / (mask.sum(dim=(1, 2)) * M).clamp(min=1.0)
        return FlowPred(v=v, u=u, mask=mask, per_utt_mse=per_utt_mse, per_utt_stop=None, t=t_utt, x0=x0_frames)

    raise TypeError(f"Unsupported model type for continuous flow post-training: {type(model).__name__}")


def velocity_preservation_loss(
    model: nn.Module,
    ref_model: nn.Module,
    replay_batch: Mapping[str, torch.Tensor],
    *,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """MSE between student velocity prediction and frozen EMA reference velocity on replay data.

    Prevents timbre drift and Turkish CER collapse during voice-lock SFT / RFT (Antalia-1 Lessons #2-#4).
    """
    mel = replay_batch["mel"]
    B, T, M = mel.shape
    dev = mel.device
    span = model.span_mask(replay_batch["mel_mask"], generator) if _is_dit_flow(model) else None
    t = model.fm.sample_t(B, dev, generator=generator)
    n_frames = ((T + model.c.patch - 1) // model.c.patch) * model.c.patch if _is_ar_flow(model) else T
    x0 = torch.randn(B, n_frames, M, device=dev, dtype=mel.dtype, generator=generator)

    st = compute_flow_predictions(model, replay_batch, t=t, x0=x0, span_mask=span)
    with torch.no_grad():
        rf = compute_flow_predictions(ref_model, replay_batch, t=t, x0=x0, span_mask=span)

    diff_sq = ((st.v.float() - rf.v.float()) ** 2) * st.mask
    return diff_sq.sum() / (st.mask.sum() * M).clamp(min=1.0)


def diffusion_nft_loss(
    model: nn.Module,
    ref_model: nn.Module,
    pos_batch: Mapping[str, torch.Tensor],
    neg_batch: Optional[Mapping[str, torch.Tensor]] = None,
    *,
    reward: Optional[torch.Tensor] = None,
    beta: float = 1.0,
    kl_weight: float = 0.05,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """DiffusionNFT (Negative-aware Fine-Tuning) directly on the forward OT-CFM velocity field.

    Constructs implicit positive and negative velocities anchored to the frozen EMA reference `v_ref`:
        v_pos = v_ref + beta * (v_theta - v_ref)
        v_neg = v_ref - beta * (v_theta - v_ref)

    Minimizing ||v_pos(y+) - u+||^2 pulls `v_theta` toward `u+`, while minimizing
    ||v_neg(y-) - u-||^2 pushes `v_theta` away from `u-` with a strictly convex, lower-bounded
    quadratic bowl (no ODE backprop, no SDE conversion, no unbounded divergence).
    """
    mel_p = pos_batch["mel"]
    B, Tp, M = mel_p.shape
    dev = mel_p.device

    if neg_batch is not None:
        Tn = neg_batch["mel"].shape[1]
        T_max = max(Tp, Tn)
        if _is_ar_flow(model):
            P = model.c.patch
            T_max = ((T_max + P - 1) // P) * P
        t = model.fm.sample_t(B, dev, generator=generator)
        x0 = torch.randn(B, T_max, M, device=dev, dtype=mel_p.dtype, generator=generator)

        p_st = compute_flow_predictions(model, pos_batch, t=t, x0=x0)
        n_st = compute_flow_predictions(model, neg_batch, t=t, x0=x0)
        with torch.no_grad():
            p_rf = compute_flow_predictions(ref_model, pos_batch, t=t, x0=x0)
            n_rf = compute_flow_predictions(ref_model, neg_batch, t=t, x0=x0)

        v_pos = p_rf.v.float() + beta * (p_st.v.float() - p_rf.v.float())
        v_neg = n_rf.v.float() - beta * (n_st.v.float() - n_rf.v.float())

        loss_pos = (((v_pos - p_st.u.float()) ** 2) * p_st.mask).sum() / (p_st.mask.sum() * M).clamp(min=1.0)
        loss_neg = (((v_neg - n_st.u.float()) ** 2) * n_st.mask).sum() / (n_st.mask.sum() * M).clamp(min=1.0)
        kl_pos = (((p_st.v.float() - p_rf.v.float()) ** 2) * p_st.mask).sum() / (p_st.mask.sum() * M).clamp(min=1.0)
        kl_neg = (((n_st.v.float() - n_rf.v.float()) ** 2) * n_st.mask).sum() / (n_st.mask.sum() * M).clamp(min=1.0)
        kl = 0.5 * (kl_pos + kl_neg)
        loss = 0.5 * (loss_pos + loss_neg) + kl_weight * kl

        margin = (p_st.per_utt_mse - p_rf.per_utt_mse) - (n_st.per_utt_mse - n_rf.per_utt_mse)
        return dict(
            loss=loss,
            nft_pos=loss_pos.detach(),
            nft_neg=loss_neg.detach(),
            kl=kl.detach(),
            mse_pos=p_st.per_utt_mse.mean().detach(),
            mse_neg=n_st.per_utt_mse.mean().detach(),
            ref_mse_pos=p_rf.per_utt_mse.mean().detach(),
            ref_mse_neg=n_rf.per_utt_mse.mean().detach(),
            pref_acc=(margin < 0).float().mean().detach(),
        )

    # Single-batch continuous reward mode: r in [0, 1]
    if reward is None:
        raise ValueError("diffusion_nft_loss requires either neg_batch or reward tensor in [0, 1]")
    r = torch.as_tensor(reward, device=dev, dtype=torch.float32).reshape(B).clamp(0.0, 1.0)
    T_max = ((Tp + model.c.patch - 1) // model.c.patch) * model.c.patch if _is_ar_flow(model) else Tp
    t = model.fm.sample_t(B, dev, generator=generator)
    x0 = torch.randn(B, T_max, M, device=dev, dtype=mel_p.dtype, generator=generator)

    st = compute_flow_predictions(model, pos_batch, t=t, x0=x0)
    with torch.no_grad():
        rf = compute_flow_predictions(ref_model, pos_batch, t=t, x0=x0)

    v_pos = rf.v.float() + beta * (st.v.float() - rf.v.float())
    v_neg = rf.v.float() - beta * (st.v.float() - rf.v.float())
    reduce_dims = tuple(range(1, st.v.dim()))
    denom = (st.mask.sum(dim=reduce_dims) * M).clamp(min=1.0)
    l_pos_utt = (((v_pos - st.u.float()) ** 2) * st.mask).sum(dim=reduce_dims) / denom
    l_neg_utt = (((v_neg - st.u.float()) ** 2) * st.mask).sum(dim=reduce_dims) / denom
    kl_utt = (((st.v.float() - rf.v.float()) ** 2) * st.mask).sum(dim=reduce_dims) / denom

    nft_term = (r * l_pos_utt + (1.0 - r) * l_neg_utt).mean()
    kl = kl_utt.mean()
    loss = nft_term + kl_weight * kl
    return dict(
        loss=loss,
        nft_pos=l_pos_utt.mean().detach(),
        nft_neg=l_neg_utt.mean().detach(),
        kl=kl.detach(),
        mse=st.per_utt_mse.mean().detach(),
    )


def flow_dpo_loss(
    model: nn.Module,
    ref_model: nn.Module,
    pos_batch: Mapping[str, torch.Tensor],
    neg_batch: Mapping[str, torch.Tensor],
    *,
    beta: float = 0.5,
    stop_dpo_weight: float = 0.1,
    sft_weight: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """Flow-DPO direct preference optimization on OT-CFM velocity MSE differences:

        L_DPO = -log sigma(-beta * [(||v_theta(pos) - u_pos||^2 - ||v_ref(pos) - u_pos||^2)
                                  - (||v_theta(neg) - u_neg||^2 - ||v_ref(neg) - u_neg||^2)])

    Uses shared timestep `t` and shared noise `eps` across `pos` and `neg` for variance
    reduction, plus an optional stop-head DPO term for `ARFlowTTS`.
    """
    mel_p = pos_batch["mel"]
    B, Tp, M = mel_p.shape
    Tn = neg_batch["mel"].shape[1]
    dev = mel_p.device
    T_max = max(Tp, Tn)
    if _is_ar_flow(model):
        P = model.c.patch
        T_max = ((T_max + P - 1) // P) * P

    t = model.fm.sample_t(B, dev, generator=generator)
    x0 = torch.randn(B, T_max, M, device=dev, dtype=mel_p.dtype, generator=generator)

    use_stop = _is_ar_flow(model) and stop_dpo_weight > 0.0
    p_st = compute_flow_predictions(model, pos_batch, t=t, x0=x0, include_stop=use_stop)
    n_st = compute_flow_predictions(model, neg_batch, t=t, x0=x0, include_stop=use_stop)
    with torch.no_grad():
        p_rf = compute_flow_predictions(ref_model, pos_batch, t=t, x0=x0, include_stop=use_stop)
        n_rf = compute_flow_predictions(ref_model, neg_batch, t=t, x0=x0, include_stop=use_stop)

    diff_pos = p_st.per_utt_mse - p_rf.per_utt_mse
    diff_neg = n_st.per_utt_mse - n_rf.per_utt_mse
    margin = diff_pos - diff_neg  # negative => student prefers y+ over y- relative to ref
    # -log(sigmoid(-beta * margin)) == softplus(beta * margin)
    dpo_flow = F.softplus(beta * margin).mean()
    loss = dpo_flow

    out: Dict[str, torch.Tensor] = dict(
        flow_dpo=dpo_flow.detach(),
        margin=margin.mean().detach(),
        mse_pos=p_st.per_utt_mse.mean().detach(),
        mse_neg=n_st.per_utt_mse.mean().detach(),
        ref_mse_pos=p_rf.per_utt_mse.mean().detach(),
        ref_mse_neg=n_rf.per_utt_mse.mean().detach(),
        pref_acc=(margin < 0).float().mean().detach(),
    )

    if use_stop and p_st.per_utt_stop is not None and n_st.per_utt_stop is not None:
        stop_margin = (p_st.per_utt_stop - p_rf.per_utt_stop) - (n_st.per_utt_stop - n_rf.per_utt_stop)
        stop_dpo = F.softplus(beta * stop_margin).mean()
        loss = loss + stop_dpo_weight * stop_dpo
        out["stop_dpo"] = stop_dpo.detach()

    if sft_weight > 0.0:
        sft_anchor = p_st.per_utt_mse.mean()
        loss = loss + sft_weight * sft_anchor
        out["sft_anchor"] = sft_anchor.detach()

    out["loss"] = loss
    return out


# ==================================================================== Shared Trainer Helpers
def _build_adamw(model: nn.Module, lr: float, wd: float = 0.01) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and "norm" not in name and "bias" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        dict(params=decay, lr=lr, weight_decay=wd),
        dict(params=no_decay, lr=lr, weight_decay=0.0),
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def _save_resume(
    path: str,
    model: nn.Module,
    ema: EMA,
    opt: torch.optim.Optimizer,
    step: int,
    cfg: V.ModelConfig,
    stage: str,
    norm: Optional[Tuple[torch.Tensor, torch.Tensor]],
    hist: List[Dict[str, Any]],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    mel_norm = None if norm is None else dict(mean=norm[0].cpu().tolist(), std=norm[1].cpu().tolist())
    payload = dict(
        stage=stage,
        step=int(step),
        kind=cfg.kind,
        cfg=V.config_to_dict(cfg),
        mel_norm=mel_norm,
        model=model.state_dict(),
        ema=ema.shadow,
        opt=opt.state_dict(),
        hist=hist,
        **(extra or {}),
    )
    torch.save(payload, path + ".part")
    os.replace(path + ".part", path)


def _save_final(
    path: str,
    model: nn.Module,
    ema: EMA,
    cfg: V.ModelConfig,
    stage: str,
    step: int,
    norm: Optional[Tuple[torch.Tensor, torch.Tensor]],
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    mel_norm = None if norm is None else dict(mean=norm[0].cpu().tolist(), std=norm[1].cpu().tolist())
    with ema.applied(model):
        merged = export_merged_state_dict(model, dtype=torch.float32)
    payload = dict(
        model=merged,
        ema=merged,
        cfg=V.config_to_dict(cfg),
        kind=cfg.kind,
        mel_norm=mel_norm,
        stage=stage,
        step=int(step),
        meta=meta or {},
    )
    torch.save(payload, path + ".part")
    os.replace(path + ".part", path)


def _append_jsonl(path: Optional[str], record: Mapping[str, Any]) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


@torch.no_grad()
def evaluate_sft(
    model: nn.Module,
    ema: EMA,
    val_items: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 8,
    device: Union[str, torch.device] = "cpu",
    norm: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    max_batches: int = 20,
) -> Dict[str, float]:
    if not val_items:
        return {}
    parts: Dict[str, List[float]] = {}
    with ema.applied(model):
        model.eval()
        g = torch.Generator(device=device).manual_seed(1234)
        for i in range(0, min(len(val_items), max_batches * batch_size), batch_size):
            b = collate_samples(val_items[i:i + batch_size], device, norm=norm)
            out = model(b["text"], b["text_mask"], b["mel"], b["mel_mask"], b["speaker"], generator=g)
            for k, v in out.items():
                if torch.is_tensor(v):
                    parts.setdefault(f"val_{k}", []).append(float(v.detach().float().mean()))
        model.train()
    return {k: float(np.mean(vs)) for k, vs in parts.items()}


def _run_sft_loop(
    model: nn.Module,
    cfg: V.ModelConfig,
    stage: str,
    target_items: Sequence[Mapping[str, Any]],
    *,
    replay_items: Optional[Sequence[Mapping[str, Any]]] = None,
    val_items: Optional[Sequence[Mapping[str, Any]]] = None,
    ref_model: Optional[nn.Module] = None,
    norm: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    steps: int = 1000,
    batch_size: int = 8,
    lr: float = 1e-4,
    min_lr_frac: float = 0.1,
    warmup: int = 50,
    schedule: str = "cosine",
    wd: float = 0.01,
    clip: float = 1.0,
    ema_decay: float = 0.995,
    replay_frac: float = 0.0,
    w_vel: float = 0.0,
    eval_every: int = 100,
    log_every: int = 25,
    save_every: int = 250,
    monitor: Optional[AutoAbortMonitor] = None,
    val_hook: Optional[Callable[[nn.Module, int], Dict[str, float]]] = None,
    out_dir: Optional[str] = None,
    run_name: Optional[str] = None,
    resume: bool = False,
    seed: int = 1337,
    device: Union[str, torch.device] = "cpu",
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    model = model.to(device)
    if ref_model is not None:
        ref_model = ref_model.to(device).eval()

    opt = _build_adamw(model, lr=lr, wd=wd)
    base_lrs = [g["lr"] for g in opt.param_groups]
    ema = EMA(model, ema_decay)
    mixer = ReplayBatchMixer(target_items, replay_items, replay_frac=replay_frac, batch_size=batch_size, seed=seed)

    run = run_name or f"{cfg.kind}_{stage}"
    resume_path = os.path.join(out_dir, f"{run}_resume.pt") if out_dir else None
    metrics_path = os.path.join(out_dir, f"{run}_metrics.jsonl") if out_dir else None
    final_path = os.path.join(out_dir, f"{run}.pt") if out_dir else None

    start_step = 0
    hist: List[Dict[str, Any]] = []
    if resume and resume_path and os.path.exists(resume_path):
        st = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        ema.shadow = st["ema"]
        opt.load_state_dict(st["opt"])
        start_step = int(st.get("step", 0))
        hist = list(st.get("hist", []))
        log(f"[{run}] resumed stage={stage} at step {start_step}")

    # Capture initial baseline validation so AutoAbortMonitor has a valid rollback point
    if monitor is not None and (val_items or val_hook):
        ev0 = evaluate_sft(model, ema, val_items or (), batch_size=batch_size, device=device, norm=norm)
        extra0 = val_hook(model, start_step) if val_hook else {}
        ev0.update(extra0)
        key0 = "val_flow" if "val_flow" in ev0 else "val_loss"
        if key0 in ev0:
            monitor.update(
                start_step,
                ev0[key0],
                model=model,
                ema=ema,
                val_timbre_z=ev0.get("val_timbre_z"),
                val_cer=ev0.get("val_cer"),
            )

    bf16 = str(device).startswith("cuda") and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    autocast = (
        (lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16))
        if str(device).startswith("cuda")
        else contextlib.nullcontext
    )

    aborted = False
    abort_reason = ""
    recent: List[Dict[str, float]] = []
    t0 = time.time()
    model.train()

    final_step = start_step
    for step in range(start_step, steps):
        mult = lr_factor(step, steps, warmup=warmup, schedule=schedule, min_lr_frac=min_lr_frac)
        for g, bl in zip(opt.param_groups, base_lrs):
            g["lr"] = bl * mult

        raw_items = mixer.next_items()
        batch = collate_samples(raw_items, device, norm=norm)

        opt.zero_grad(set_to_none=True)
        with autocast():
            out = model(batch["text"], batch["text_mask"], batch["mel"], batch["mel_mask"], batch["speaker"])
            total_loss = out["loss"]
            vel_val = 0.0
            if w_vel > 0.0 and ref_model is not None:
                rmask = batch["is_replay"]
                if bool(rmask.any()):
                    rb = slice_batch(batch, rmask)
                    v_loss = velocity_preservation_loss(model, ref_model, rb)
                    total_loss = total_loss + w_vel * v_loss
                    vel_val = float(v_loss.detach().float())

        total_loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
        opt.step()
        ema.update(model, step)
        final_step = step + 1

        rec_step = {k: float(v.detach().float().mean()) for k, v in out.items() if torch.is_tensor(v)}
        rec_step["total_loss"] = float(total_loss.detach().float())
        if w_vel > 0.0:
            rec_step["vel_pres"] = vel_val
        rec_step["gn"] = gn
        recent.append(rec_step)
        recent = recent[-50:]

        if log_every > 0 and (final_step % log_every == 0 or final_step == steps):
            means = {k: float(np.mean([r[k] for r in recent if k in r])) for k in recent[-1]}
            row = dict(stage=stage, step=final_step, lr_mult=round(mult, 4), replay_frac=round(mixer.realized_replay_frac, 4), **means)
            _append_jsonl(metrics_path, row)
            log(f"[{run}] step {final_step}/{steps} loss={means['total_loss']:.4f}"
                + (f" vel={means['vel_pres']:.4f}" if "vel_pres" in means else "")
                + f" gn={means['gn']:.2f}")

        if save_every > 0 and resume_path and final_step % save_every == 0:
            _save_resume(resume_path, model, ema, opt, final_step, cfg, stage, norm, hist)

        if eval_every > 0 and (final_step % eval_every == 0 or final_step == steps):
            ev = evaluate_sft(model, ema, val_items or (), batch_size=batch_size, device=device, norm=norm)
            if val_hook:
                ev.update(val_hook(model, final_step))
            tr_mean = {k: float(np.mean([r[k] for r in recent if k in r])) for k in recent[-1]}
            entry = dict(stage=stage, step=final_step, train=tr_mean, **ev)
            hist.append(entry)
            _append_jsonl(metrics_path, dict(event="eval", **entry))
            if resume_path:
                _save_resume(resume_path, model, ema, opt, final_step, cfg, stage, norm, hist)
            if monitor is not None and ev:
                key = "val_flow" if "val_flow" in ev else "val_loss"
                if key in ev:
                    should_abort, reason = monitor.update(
                        final_step,
                        ev[key],
                        model=model,
                        ema=ema,
                        val_timbre_z=ev.get("val_timbre_z"),
                        val_cer=ev.get("val_cer"),
                    )
                    if should_abort:
                        aborted = True
                        abort_reason = reason
                        monitor.restore_best(model, ema=ema)
                        log(f"[{run}] AutoAbort triggered at step {final_step} ({reason}); restored best step {monitor.best_step}")
                        break

    if final_path:
        _save_final(final_path, model, ema, cfg, stage, final_step, norm, meta=dict(aborted=aborted, abort_reason=abort_reason))

    return dict(
        stage=stage,
        steps_completed=final_step,
        aborted=aborted,
        abort_reason=abort_reason,
        realized_replay_frac=mixer.realized_replay_frac,
        minutes=(time.time() - t0) / 60.0,
        hist=hist,
        final_loss=float(recent[-1]["total_loss"]) if recent else float("nan"),
        ema=ema,
        ckpt_path=final_path,
    )


# ==================================================================== 4-Stage Post-Training API
def stage1_anneal(
    model: nn.Module,
    cfg: V.ModelConfig,
    clean_items: Sequence[Mapping[str, Any]],
    *,
    val_items: Optional[Sequence[Mapping[str, Any]]] = None,
    norm: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    steps: int = 2000,
    batch_size: int = 8,
    lr: float = 1e-4,
    min_lr_frac: float = 0.05,
    warmup: int = 100,
    schedule: str = "cosine",
    wd: float = 0.01,
    clip: float = 1.0,
    ema_decay: float = 0.995,
    eval_every: int = 200,
    log_every: int = 50,
    save_every: int = 500,
    out_dir: Optional[str] = None,
    run_name: Optional[str] = None,
    resume: bool = False,
    seed: int = 1337,
    device: Union[str, torch.device] = "cpu",
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Stage 1: Clean Expressive Mid-Training / Annealing with cosine or WSD LR decay."""
    return _run_sft_loop(
        model,
        cfg,
        "anneal",
        clean_items,
        val_items=val_items,
        norm=norm,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        min_lr_frac=min_lr_frac,
        warmup=warmup,
        schedule=schedule,
        wd=wd,
        clip=clip,
        ema_decay=ema_decay,
        replay_frac=0.0,
        w_vel=0.0,
        eval_every=eval_every,
        log_every=log_every,
        save_every=save_every,
        out_dir=out_dir,
        run_name=run_name,
        resume=resume,
        seed=seed,
        device=device,
        log=log,
    )


def stage2_voice_lock(
    model: nn.Module,
    cfg: V.ModelConfig,
    target_items: Sequence[Mapping[str, Any]],
    replay_items: Sequence[Mapping[str, Any]],
    *,
    val_items: Optional[Sequence[Mapping[str, Any]]] = None,
    norm: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    use_lora: bool = False,
    lora_r: int = 32,
    lora_alpha: Optional[float] = None,
    lora_targets: Sequence[str] = DEFAULT_LORA_TARGETS,
    freeze_base: bool = True,
    replay_frac: float = 0.45,
    w_vel: float = 0.5,
    steps: int = 1000,
    batch_size: int = 8,
    lr: float = 1e-4,
    min_lr_frac: float = 0.1,
    warmup: int = 50,
    schedule: str = "cosine",
    wd: float = 0.01,
    clip: float = 1.0,
    ema_decay: float = 0.995,
    eval_every: int = 100,
    log_every: int = 25,
    save_every: int = 250,
    patience: int = 3,
    max_val_regression: float = 0.15,
    max_timbre_z: Optional[float] = None,
    max_cer: Optional[float] = None,
    val_hook: Optional[Callable[[nn.Module, int], Dict[str, float]]] = None,
    out_dir: Optional[str] = None,
    run_name: Optional[str] = None,
    resume: bool = False,
    seed: int = 1337,
    device: Union[str, torch.device] = "cpu",
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Stage 2: Consistency Voice-Lock SFT.

    - Clones frozen EMA reference BEFORE attaching adapters / updating weights.
    - Optionally attaches zero-init LoRA adapters (`use_lora=True`).
    - Mixes foundation replay (`replay_frac=0.45`) with target voice (`55%`).
    - Adds velocity-preservation MSE (`w_vel=0.5`) against frozen EMA ref on replay items.
    - Guards training with `AutoAbortMonitor` (auto-stops & restores best weights on regression).
    """
    ref_model = clone_frozen_ref(model)
    # Warm-start unseen target speaker embedding (e.g. ME=6) from MALE(4) so step 0 starts in-distribution
    if hasattr(model, "spk") and hasattr(model.spk, "weight"):
        tgt_spks = {int(it.get("speaker", lab.ME)) for it in target_items}
        rep_spks = {int(it.get("speaker", lab.MALE)) for it in replay_items}
        if lab.ME in tgt_spks and lab.ME not in rep_spks and model.spk.weight.shape[0] > max(lab.ME, lab.MALE):
            with torch.no_grad():
                model.spk.weight[lab.ME].copy_(model.spk.weight[lab.MALE])
    wrapped: List[str] = []
    if use_lora:
        wrapped = attach_lora(model, r=lora_r, alpha=lora_alpha, targets=lora_targets, freeze_base=freeze_base)
        # Always keep speaker embeddings trainable so a new target voice (e.g. ME=6) can lock cleanly
        if hasattr(model, "spk"):
            for p in model.spk.parameters():
                p.requires_grad_(True)

    monitor = AutoAbortMonitor(
        patience=patience,
        max_val_regression=max_val_regression,
        max_timbre_z=max_timbre_z,
        max_cer=max_cer,
    )
    res = _run_sft_loop(
        model,
        cfg,
        "voice_lock",
        target_items,
        replay_items=replay_items,
        val_items=val_items,
        ref_model=ref_model,
        norm=norm,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        min_lr_frac=min_lr_frac,
        warmup=warmup,
        schedule=schedule,
        wd=wd,
        clip=clip,
        ema_decay=ema_decay,
        replay_frac=replay_frac,
        w_vel=w_vel,
        eval_every=eval_every,
        log_every=log_every,
        save_every=save_every,
        monitor=monitor,
        val_hook=val_hook,
        out_dir=out_dir,
        run_name=run_name,
        resume=resume,
        seed=seed,
        device=device,
        log=log,
    )
    res["lora_modules"] = wrapped
    res["best_val"] = monitor.best_val
    res["best_step"] = monitor.best_step
    return res


def stage3_short_utterance(
    model: nn.Module,
    cfg: V.ModelConfig,
    short_items: Sequence[Mapping[str, Any]],
    full_sentence_items: Sequence[Mapping[str, Any]],
    *,
    val_items: Optional[Sequence[Mapping[str, Any]]] = None,
    norm: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    max_short_seconds: float = 1.6,
    fps: float = 25.0,
    replay_frac: float = 0.50,
    w_vel: float = 0.25,
    steps: int = 750,
    batch_size: int = 8,
    lr: float = 5e-5,
    min_lr_frac: float = 0.1,
    warmup: int = 50,
    schedule: str = "cosine",
    wd: float = 0.01,
    clip: float = 1.0,
    ema_decay: float = 0.995,
    eval_every: int = 100,
    log_every: int = 25,
    save_every: int = 250,
    patience: int = 3,
    max_val_regression: float = 0.15,
    out_dir: Optional[str] = None,
    run_name: Optional[str] = None,
    resume: bool = False,
    seed: int = 1337,
    device: Union[str, torch.device] = "cpu",
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Stage 3: Short-Utterance SFT mixing 1-3 word utterances (<=1.6s) 50/50 with full sentences."""
    filtered_short = []
    for it in short_items:
        dur = it.get("dur_s")
        if dur is None and "feat" in it:
            dur = len(_load_feat_array(it["feat"])) / max(fps, 1e-6)
        if dur is None or float(dur) <= max_short_seconds:
            filtered_short.append(it)
    if not filtered_short:
        raise ValueError(f"No short utterances found with dur_s <= {max_short_seconds}s")

    ref_model = clone_frozen_ref(model) if w_vel > 0.0 else None
    monitor = AutoAbortMonitor(patience=patience, max_val_regression=max_val_regression)
    res = _run_sft_loop(
        model,
        cfg,
        "short_sft",
        filtered_short,
        replay_items=full_sentence_items,
        val_items=val_items,
        ref_model=ref_model,
        norm=norm,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        min_lr_frac=min_lr_frac,
        warmup=warmup,
        schedule=schedule,
        wd=wd,
        clip=clip,
        ema_decay=ema_decay,
        replay_frac=replay_frac,
        w_vel=w_vel,
        eval_every=eval_every,
        log_every=log_every,
        save_every=save_every,
        monitor=monitor,
        out_dir=out_dir,
        run_name=run_name,
        resume=resume,
        seed=seed,
        device=device,
        log=log,
    )
    res["n_short_kept"] = len(filtered_short)
    return res


def select_rft_winners(
    grouped_rollouts: Union[Mapping[Any, Sequence[Mapping[str, Any]]], Sequence[Sequence[Mapping[str, Any]]]],
    *,
    min_margin_over_median: float = 0.25,
    profile: Optional[R.TargetVoiceProfile] = None,
    weights: Optional[R.RewardWeights] = None,
    gate: Optional[R.HardGateConfig] = None,
) -> List[Dict[str, Any]]:
    """Select top-1 passing rollout per prompt group whose reward beats the group median
    by at least `min_margin_over_median`."""
    groups = list(grouped_rollouts.items()) if isinstance(grouped_rollouts, Mapping) else list(enumerate(grouped_rollouts))
    winners: List[Dict[str, Any]] = []
    for gid, rollouts in groups:
        if not rollouts:
            continue
        scored = [
            (
                r["reward_result"] if isinstance(r.get("reward_result"), R.RewardResult)
                else (
                    R.RewardResult(passed=bool(r["passed"]), total_reward=float(r["total_reward"]))
                    if ("passed" in r and "total_reward" in r and profile is None and weights is None and gate is None)
                    else R.score_candidate(r, profile=profile, weights=weights, gate=gate)
                ),
                r,
            )
            for r in rollouts
        ]
        all_rewards = [res.total_reward for res, _ in scored]
        median_r = float(np.median(all_rewards))
        passing = sorted([(res, r) for res, r in scored if res.passed], key=lambda x: x[0].total_reward, reverse=True)
        if not passing:
            continue
        best_res, best_item = passing[0]
        if best_res.total_reward - median_r >= min_margin_over_median:
            item = dict(best_item)
            item["group_id"] = gid
            item["total_reward"] = best_res.total_reward
            item["margin_over_median"] = best_res.total_reward - median_r
            if "feat" not in item and ("feat_path" in item or "latent_path" in item):
                item["feat"] = _load_feat_array(item.get("feat_path", item.get("latent_path")))
            winners.append(item)
    return winners


def stage4_rft(
    model: nn.Module,
    cfg: V.ModelConfig,
    grouped_rollouts: Union[Mapping[Any, Sequence[Mapping[str, Any]]], Sequence[Sequence[Mapping[str, Any]]]],
    replay_items: Sequence[Mapping[str, Any]],
    *,
    val_items: Optional[Sequence[Mapping[str, Any]]] = None,
    norm: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    min_margin: float = 0.25,
    profile: Optional[R.TargetVoiceProfile] = None,
    weights: Optional[R.RewardWeights] = None,
    gate: Optional[R.HardGateConfig] = None,
    replay_frac: float = 0.45,
    w_vel: float = 0.5,
    steps: int = 600,
    batch_size: int = 8,
    lr: float = 5e-5,
    min_lr_frac: float = 0.1,
    warmup: int = 30,
    schedule: str = "cosine",
    wd: float = 0.01,
    clip: float = 1.0,
    ema_decay: float = 0.995,
    eval_every: int = 100,
    log_every: int = 25,
    save_every: int = 250,
    patience: int = 3,
    max_val_regression: float = 0.15,
    out_dir: Optional[str] = None,
    run_name: Optional[str] = None,
    resume: bool = False,
    seed: int = 1337,
    device: Union[str, torch.device] = "cpu",
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Stage 4A: Iterative RFT (Best-of-N Rejection Sampling FT) with replay & velocity preservation."""
    winners = select_rft_winners(
        grouped_rollouts,
        min_margin_over_median=min_margin,
        profile=profile,
        weights=weights,
        gate=gate,
    )
    if not winners:
        raise ValueError("No rollout winners passed hard gate and exceeded group median by min_margin")

    ref_model = clone_frozen_ref(model)
    monitor = AutoAbortMonitor(patience=patience, max_val_regression=max_val_regression)
    res = _run_sft_loop(
        model,
        cfg,
        "rft",
        winners,
        replay_items=replay_items,
        val_items=val_items,
        ref_model=ref_model,
        norm=norm,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        min_lr_frac=min_lr_frac,
        warmup=warmup,
        schedule=schedule,
        wd=wd,
        clip=clip,
        ema_decay=ema_decay,
        replay_frac=replay_frac,
        w_vel=w_vel,
        eval_every=eval_every,
        log_every=log_every,
        save_every=save_every,
        monitor=monitor,
        out_dir=out_dir,
        run_name=run_name,
        resume=resume,
        seed=seed,
        device=device,
        log=log,
    )
    res["n_rft_winners"] = len(winners)
    return res


def stage4_preference_train(
    model: nn.Module,
    cfg: V.ModelConfig,
    pref_pairs: Sequence[Mapping[str, Any]],
    *,
    method: str = "dpo",
    val_pairs: Optional[Sequence[Mapping[str, Any]]] = None,
    replay_items: Optional[Sequence[Mapping[str, Any]]] = None,
    norm: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    use_lora: bool = False,
    lora_r: int = 32,
    lora_alpha: Optional[float] = None,
    lora_targets: Sequence[str] = DEFAULT_LORA_TARGETS,
    freeze_base: bool = True,
    beta: float = 0.5,
    kl_weight: float = 0.05,
    stop_dpo_weight: float = 0.1,
    sft_weight: float = 0.0,
    w_vel: float = 0.0,
    steps: int = 500,
    batch_size: int = 4,
    lr: float = 5e-5,
    min_lr_frac: float = 0.1,
    warmup: int = 25,
    schedule: str = "cosine",
    wd: float = 0.01,
    clip: float = 1.0,
    ema_decay: float = 0.995,
    eval_every: int = 50,
    log_every: int = 20,
    save_every: int = 200,
    patience: int = 3,
    max_val_regression: float = 0.25,
    out_dir: Optional[str] = None,
    run_name: Optional[str] = None,
    resume: bool = False,
    seed: int = 1337,
    device: Union[str, torch.device] = "cpu",
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Stage 4B: Direct Preference Post-Training with DiffusionNFT (`method='nft'`) or Flow-DPO (`method='dpo'`)."""
    method = method.lower().strip()
    if method not in ("nft", "dpo"):
        raise ValueError(f"stage4_preference_train method must be 'nft' or 'dpo', got {method!r}")
    if len(pref_pairs) == 0:
        raise ValueError("stage4_preference_train requires non-empty pref_pairs")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model.to(device)
    ref_model = clone_frozen_ref(model).to(device)

    wrapped: List[str] = []
    if use_lora:
        wrapped = attach_lora(model, r=lora_r, alpha=lora_alpha, targets=lora_targets, freeze_base=freeze_base)

    opt = _build_adamw(model, lr=lr, wd=wd)
    base_lrs = [g["lr"] for g in opt.param_groups]
    ema = EMA(model, ema_decay)
    monitor = AutoAbortMonitor(patience=patience, max_val_regression=max_val_regression)

    replay_mixer = (
        ReplayBatchMixer(replay_items, None, replay_frac=0.0, batch_size=batch_size, seed=seed + 7)
        if (replay_items and w_vel > 0.0)
        else None
    )

    run = run_name or f"{cfg.kind}_{method}"
    resume_path = os.path.join(out_dir, f"{run}_resume.pt") if out_dir else None
    metrics_path = os.path.join(out_dir, f"{run}_metrics.jsonl") if out_dir else None
    final_path = os.path.join(out_dir, f"{run}.pt") if out_dir else None

    start_step = 0
    hist: List[Dict[str, Any]] = []
    if resume and resume_path and os.path.exists(resume_path):
        st = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        ema.shadow = st["ema"]
        opt.load_state_dict(st["opt"])
        start_step = int(st.get("step", 0))
        hist = list(st.get("hist", []))
        log(f"[{run}] resumed {method} at step {start_step}")

    @torch.no_grad()
    def eval_prefs() -> Dict[str, float]:
        if not val_pairs:
            return {}
        parts: Dict[str, List[float]] = {}
        with ema.applied(model):
            model.eval()
            g = torch.Generator(device=device).manual_seed(4321)
            for i in range(0, len(val_pairs), batch_size):
                pb, nb = collate_pref_pairs(val_pairs[i:i + batch_size], device, norm=norm)
                if method == "nft":
                    out = diffusion_nft_loss(model, ref_model, pb, nb, beta=beta, kl_weight=kl_weight, generator=g)
                else:
                    out = flow_dpo_loss(
                        model, ref_model, pb, nb, beta=beta, stop_dpo_weight=stop_dpo_weight, sft_weight=sft_weight, generator=g
                    )
                for k, v in out.items():
                    parts.setdefault(f"val_{k}", []).append(float(v.detach().float()))
            model.train()
        return {k: float(np.mean(vs)) for k, vs in parts.items()}

    if val_pairs:
        ev0 = eval_prefs()
        if "val_loss" in ev0:
            monitor.update(start_step, ev0["val_loss"], model=model, ema=ema)

    pairs_list = list(pref_pairs)
    order: np.ndarray = np.array([], dtype=np.int64)
    ptr = 0
    recent: List[Dict[str, float]] = []
    aborted = False
    abort_reason = ""
    t0 = time.time()
    model.train()
    final_step = start_step

    for step in range(start_step, steps):
        mult = lr_factor(step, steps, warmup=warmup, schedule=schedule, min_lr_frac=min_lr_frac)
        for g, bl in zip(opt.param_groups, base_lrs):
            g["lr"] = bl * mult

        batch_pairs: List[Mapping[str, Any]] = []
        for _ in range(batch_size):
            if ptr >= len(order):
                order = rng.permutation(len(pairs_list))
                ptr = 0
            batch_pairs.append(pairs_list[int(order[ptr])])
            ptr += 1

        pb, nb = collate_pref_pairs(batch_pairs, device, norm=norm)
        opt.zero_grad(set_to_none=True)
        if method == "nft":
            out = diffusion_nft_loss(model, ref_model, pb, nb, beta=beta, kl_weight=kl_weight)
        else:
            out = flow_dpo_loss(
                model, ref_model, pb, nb, beta=beta, stop_dpo_weight=stop_dpo_weight, sft_weight=sft_weight
            )
        loss = out["loss"]
        if replay_mixer is not None and w_vel > 0.0:
            rb = collate_samples(replay_mixer.next_items(), device, norm=norm)
            v_loss = velocity_preservation_loss(model, ref_model, rb)
            loss = loss + w_vel * v_loss
            out["vel_pres"] = v_loss.detach()

        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
        opt.step()
        ema.update(model, step)
        final_step = step + 1

        rec_step = {k: float(v.detach().float()) for k, v in out.items() if torch.is_tensor(v)}
        rec_step["total_loss"] = float(loss.detach().float())
        rec_step["gn"] = gn
        recent.append(rec_step)
        recent = recent[-50:]

        if log_every > 0 and (final_step % log_every == 0 or final_step == steps):
            means = {k: float(np.mean([r[k] for r in recent if k in r])) for k in recent[-1]}
            row = dict(stage=method, step=final_step, lr_mult=round(mult, 4), **means)
            _append_jsonl(metrics_path, row)
            log(f"[{run}] step {final_step}/{steps} loss={means['total_loss']:.4f} "
                f"mse+={means.get('mse_pos', 0.0):.4f} mse-={means.get('mse_neg', 0.0):.4f} "
                f"acc={means.get('pref_acc', 0.0):.2f}")

        if save_every > 0 and resume_path and final_step % save_every == 0:
            _save_resume(resume_path, model, ema, opt, final_step, cfg, method, norm, hist)

        if eval_every > 0 and (final_step % eval_every == 0 or final_step == steps):
            ev = eval_prefs()
            tr_mean = {k: float(np.mean([r[k] for r in recent if k in r])) for k in recent[-1]}
            entry = dict(stage=method, step=final_step, train=tr_mean, **ev)
            hist.append(entry)
            _append_jsonl(metrics_path, dict(event="eval", **entry))
            if resume_path:
                _save_resume(resume_path, model, ema, opt, final_step, cfg, method, norm, hist)
            if "val_loss" in ev:
                should_abort, reason = monitor.update(final_step, ev["val_loss"], model=model, ema=ema)
                if should_abort:
                    aborted = True
                    abort_reason = reason
                    monitor.restore_best(model, ema=ema)
                    log(f"[{run}] AutoAbort triggered at step {final_step} ({reason}); restored best step {monitor.best_step}")
                    break

    if final_path:
        _save_final(final_path, model, ema, cfg, method, final_step, norm, meta=dict(aborted=aborted, abort_reason=abort_reason))

    return dict(
        stage=method,
        steps_completed=final_step,
        aborted=aborted,
        abort_reason=abort_reason,
        lora_modules=wrapped,
        minutes=(time.time() - t0) / 60.0,
        hist=hist,
        final_loss=float(recent[-1]["total_loss"]) if recent else float("nan"),
        final_metrics=dict(recent[-1]) if recent else {},
        ema=ema,
        ckpt_path=final_path,
    )


# ==================================================================== Rollout manifest helper
def _load_grouped_rollouts(path: str, default_speaker: int = lab.ME) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    with open(os.path.expanduser(path), "r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            gid = str(rec.get("group_id", rec.get("prompt_id", rec.get("text", f"g{idx}"))))
            rec.setdefault("speaker", default_speaker)
            grouped.setdefault(gid, []).append(rec)
    return grouped


# ==================================================================== CLI
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["anneal", "voice_lock", "short_sft", "rft", "nft", "dpo"])
    ap.add_argument("--ckpt", required=True, help="Starting checkpoint (.pt); EMA weights extracted automatically")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "v4_posttrain"))
    ap.add_argument("--run", default=None, help="Run name (default <kind>_<stage>)")
    ap.add_argument("--target_data", "--data", dest="target_data", nargs="*", default=[],
                    help="Target data paths (.npz shards/dirs or .jsonl manifests)")
    ap.add_argument("--replay_data", nargs="*", default=[],
                    help="Foundation replay data paths (.npz shards/dirs or .jsonl manifests)")
    ap.add_argument("--val_data", nargs="*", default=[],
                    help="Optional validation data paths")
    ap.add_argument("--rollout_manifest", default=None, help="Rollout JSONL for --stage rft / nft / dpo")
    ap.add_argument("--pref_manifest", default=None, help="Preference pairs JSONL for --stage nft / dpo")
    ap.add_argument("--speaker", type=int, default=lab.ME)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--min_lr_frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "wsd"])
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--lora", action="store_true", help="Attach ZeroInitLoRALinear adapters")
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=float, default=None)
    ap.add_argument("--lora_targets", nargs="+", default=list(DEFAULT_LORA_TARGETS))
    ap.add_argument("--no_freeze_base", action="store_true")
    ap.add_argument("--replay_frac", type=float, default=None)
    ap.add_argument("--w_vel", type=float, default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--kl_weight", type=float, default=0.05)
    ap.add_argument("--stop_dpo_weight", type=float, default=0.1)
    ap.add_argument("--sft_weight", type=float, default=0.0)
    ap.add_argument("--min_margin", type=float, default=0.25)
    ap.add_argument("--max_short_seconds", type=float, default=1.6)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--max_val_regression", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)

    stage_defaults = {
        "anneal": dict(steps=2000, lr=1e-4, replay_frac=0.0, w_vel=0.0, beta=1.0),
        "voice_lock": dict(steps=1000, lr=1e-4, replay_frac=0.45, w_vel=0.5, beta=1.0),
        "short_sft": dict(steps=750, lr=5e-5, replay_frac=0.50, w_vel=0.25, beta=1.0),
        "rft": dict(steps=600, lr=5e-5, replay_frac=0.45, w_vel=0.5, beta=1.0),
        "nft": dict(steps=500, lr=5e-5, replay_frac=0.0, w_vel=0.0, beta=1.0),
        "dpo": dict(steps=500, lr=5e-5, replay_frac=0.0, w_vel=0.0, beta=0.5),
    }[a.stage]
    for k, v in stage_defaults.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    return a


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    a = parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    model, cfg, norm, _ = load_v4_checkpoint(a.ckpt, device=a.device, prefer_ema=True)
    if not is_mel(cfg.kind):
        raise SystemExit(f"posttrain_v4.py supports continuous flow models only, got {cfg.kind!r}")

    fps = FEATS[cfg.feat][0]
    run = a.run or f"{cfg.kind}_{a.stage}"

    val_items = load_samples_from_paths(a.val_data, default_speaker=a.speaker, fps=fps) if a.val_data else []
    replay_items = load_samples_from_paths(a.replay_data, default_speaker=a.speaker, fps=fps) if a.replay_data else []

    if a.stage == "anneal":
        if not a.target_data:
            raise SystemExit("--stage anneal requires --target_data")
        target_items = load_samples_from_paths(a.target_data, default_speaker=a.speaker, fps=fps)
        return stage1_anneal(
            model, cfg, target_items, val_items=val_items, norm=norm, steps=a.steps, batch_size=a.batch_size,
            lr=a.lr, min_lr_frac=a.min_lr_frac, warmup=a.warmup, schedule=a.schedule, wd=a.wd, clip=a.clip,
            ema_decay=a.ema, eval_every=a.eval_every, log_every=a.log_every, save_every=a.save_every,
            out_dir=a.out, run_name=run, resume=a.resume, seed=a.seed, device=a.device,
        )

    if a.stage == "voice_lock":
        if not a.target_data or not replay_items:
            raise SystemExit("--stage voice_lock requires --target_data and --replay_data")
        target_items = load_samples_from_paths(a.target_data, default_speaker=a.speaker, fps=fps)
        return stage2_voice_lock(
            model, cfg, target_items, replay_items, val_items=val_items, norm=norm,
            use_lora=a.lora, lora_r=a.lora_r, lora_alpha=a.lora_alpha, lora_targets=a.lora_targets,
            freeze_base=not a.no_freeze_base, replay_frac=a.replay_frac, w_vel=a.w_vel,
            steps=a.steps, batch_size=a.batch_size, lr=a.lr, min_lr_frac=a.min_lr_frac, warmup=a.warmup,
            schedule=a.schedule, wd=a.wd, clip=a.clip, ema_decay=a.ema, eval_every=a.eval_every,
            log_every=a.log_every, save_every=a.save_every, patience=a.patience,
            max_val_regression=a.max_val_regression, out_dir=a.out, run_name=run, resume=a.resume,
            seed=a.seed, device=a.device,
        )

    if a.stage == "short_sft":
        if not a.target_data or not replay_items:
            raise SystemExit("--stage short_sft requires --target_data (short clips) and --replay_data (full sentences)")
        short_items = load_samples_from_paths(
            a.target_data, default_speaker=a.speaker, fps=fps, max_seconds=a.max_short_seconds
        )
        return stage3_short_utterance(
            model, cfg, short_items, replay_items, val_items=val_items, norm=norm,
            max_short_seconds=a.max_short_seconds, fps=fps, replay_frac=a.replay_frac, w_vel=a.w_vel,
            steps=a.steps, batch_size=a.batch_size, lr=a.lr, min_lr_frac=a.min_lr_frac, warmup=a.warmup,
            schedule=a.schedule, wd=a.wd, clip=a.clip, ema_decay=a.ema, eval_every=a.eval_every,
            log_every=a.log_every, save_every=a.save_every, patience=a.patience,
            max_val_regression=a.max_val_regression, out_dir=a.out, run_name=run, resume=a.resume,
            seed=a.seed, device=a.device,
        )

    if a.stage == "rft":
        if not a.rollout_manifest or not replay_items:
            raise SystemExit("--stage rft requires --rollout_manifest and --replay_data")
        grouped = _load_grouped_rollouts(a.rollout_manifest, default_speaker=a.speaker)
        return stage4_rft(
            model, cfg, grouped, replay_items, val_items=val_items, norm=norm, min_margin=a.min_margin,
            replay_frac=a.replay_frac, w_vel=a.w_vel, steps=a.steps, batch_size=a.batch_size, lr=a.lr,
            min_lr_frac=a.min_lr_frac, warmup=a.warmup, schedule=a.schedule, wd=a.wd, clip=a.clip,
            ema_decay=a.ema, eval_every=a.eval_every, log_every=a.log_every, save_every=a.save_every,
            patience=a.patience, max_val_regression=a.max_val_regression, out_dir=a.out, run_name=run,
            resume=a.resume, seed=a.seed, device=a.device,
        )

    # Stage 4B: nft or dpo
    if a.pref_manifest:
        pref_pairs = load_pref_pairs_from_manifest(a.pref_manifest, default_speaker=a.speaker)
    elif a.rollout_manifest:
        grouped = _load_grouped_rollouts(a.rollout_manifest, default_speaker=a.speaker)
        pref_pairs = R.build_preference_pairs(grouped, min_margin=a.min_margin)
    else:
        raise SystemExit(f"--stage {a.stage} requires --pref_manifest or --rollout_manifest")

    return stage4_preference_train(
        model, cfg, pref_pairs, method=a.stage, replay_items=replay_items or None, norm=norm,
        use_lora=a.lora, lora_r=a.lora_r, lora_alpha=a.lora_alpha, lora_targets=a.lora_targets,
        freeze_base=not a.no_freeze_base, beta=a.beta, kl_weight=a.kl_weight,
        stop_dpo_weight=a.stop_dpo_weight, sft_weight=a.sft_weight, w_vel=a.w_vel,
        steps=a.steps, batch_size=a.batch_size, lr=a.lr, min_lr_frac=a.min_lr_frac, warmup=a.warmup,
        schedule=a.schedule, wd=a.wd, clip=a.clip, ema_decay=a.ema, eval_every=a.eval_every,
        log_every=a.log_every, save_every=a.save_every, patience=a.patience,
        max_val_regression=a.max_val_regression, out_dir=a.out, run_name=run, resume=a.resume,
        seed=a.seed, device=a.device,
    )


if __name__ == "__main__":
    main()
