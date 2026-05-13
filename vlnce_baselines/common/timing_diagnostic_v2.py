"""
Timing Diagnostic v2 for VLN-CE instruction grounding analysis.

Design notes
------------
- Two attention sources are tracked:
    * Type A "xenc"     : CrossmodalEncoder's per-layer visn->lang attention
                          (one (B,H,Q,L) tensor per x_layer)
    * Type B "decision" : graph_query_text attention used right before
                          the navigation logit (single (B,H,Q,L) tensor)
- All attention scores are RAW logits with negative-infinity masking already
  applied for padding tokens. We softmax along the L axis ourselves.
- For each step we extract the attention row corresponding to the chosen
  action's gmap query (query_idx = chosen action index).
- Subword pieces are merged into words using the same merge logic that the
  legacy attention dump in ss_trainer uses.
- Per-step features are recorded together with success/sdtw/spl labels so
  that group analyses (success vs fail, etc.) can run after eval finishes.

Public API
----------
- TimingCollector: accumulates raw attention rows during a rollout
- analyze_corpus(records, out_dir): runs all group analyses, dumps JSON+plots

The collector is decoupled from the trainer; ss_trainer calls
`collector.start_episode(...)`, `collector.record_step(...)`, and
`collector.finish_episode(metrics)`.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# ----------------------------------------------------------------------------
# Token / merge helpers (mirror the helpers already living in ss_trainer)
# ----------------------------------------------------------------------------
DEFAULT_SPECIAL_TOKENS = {
    "[PAD]", "[CLS]", "[SEP]",
    "<pad>", "<s>", "</s>", "<unk>", "<mask>",
}


def build_merge_groups(
    tokens_masked: List[str],
    special_tokens: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[List[int]]]:
    """Merge subword tokens back into whole words.

    `tokens_masked` is the list of subword tokens for indices where the
    instruction mask is 1 (i.e. real tokens; pad already removed).
    The returned `groups` is a list whose i-th entry is the list of
    indices INTO `tokens_masked` that combined into the i-th merged word.
    Special tokens (CLS, SEP, etc.) are dropped entirely.
    """
    special = set(special_tokens) if special_tokens is not None else set(DEFAULT_SPECIAL_TOKENS)

    is_wordpiece = any(t.startswith("##") for t in tokens_masked)
    is_sentencepiece = (not is_wordpiece) and any("\u2581" in t for t in tokens_masked)

    merged_tokens: List[str] = []
    groups: List[List[int]] = []
    for j, tok in enumerate(tokens_masked):
        if tok in special:
            continue

        if is_wordpiece:
            if tok.startswith("##") and merged_tokens:
                merged_tokens[-1] = merged_tokens[-1] + tok[2:]
                groups[-1].append(j)
            else:
                merged_tokens.append(tok)
                groups.append([j])
        elif is_sentencepiece:
            if tok.startswith("\u2581") or not merged_tokens:
                clean = tok[1:] if tok.startswith("\u2581") else tok
                merged_tokens.append(clean)
                groups.append([j])
            else:
                merged_tokens[-1] = merged_tokens[-1] + tok
                groups[-1].append(j)
        else:
            merged_tokens.append(tok)
            groups.append([j])

    merged_tokens = [t if t != "" else "_" for t in merged_tokens]
    return merged_tokens, groups


# ----------------------------------------------------------------------------
# Per-step feature extraction from one (raw, pre-softmax) attention row.
# ----------------------------------------------------------------------------
def _softmax_row(scores: torch.Tensor) -> np.ndarray:
    """`scores`: (L,) raw logits along instruction axis. Returns 1D probs."""
    s = scores.detach().float()
    probs = torch.softmax(s, dim=-1)
    return probs.cpu().numpy()


def attention_row_for_action(
    cross_attn_scores: torch.Tensor,
    env_idx: int,
    query_idx: int,
) -> np.ndarray:
    """Extract the (token-axis) attention probability vector for one env/action.

    `cross_attn_scores`: (B, H, Q, L) raw scores.
    Returns: (L,) probabilities averaged across heads, for the chosen
             query (= chosen action index). If query_idx is invalid, falls
             back to averaging across queries too.
    """
    if cross_attn_scores is None:
        return np.empty(0, dtype=np.float32)
    s = cross_attn_scores
    if s.dim() == 4:
        s = s[int(env_idx)]
    # s: (H, Q, L)
    probs = torch.softmax(s.detach().float(), dim=-1)  # softmax along L
    if probs.dim() == 3 and 0 <= int(query_idx) < int(probs.shape[1]):
        row = probs[:, int(query_idx), :].mean(dim=0)
    else:
        row = probs.mean(dim=(0, 1))
    return row.cpu().numpy().astype(np.float32)


def merge_subword_weights(
    masked_weights: np.ndarray,
    merge_groups: List[List[int]],
    renormalize: bool = True,
) -> np.ndarray:
    """Sum subword probabilities into word probabilities.

    `masked_weights`: 1D array of length == number of unpadded tokens
                       (i.e. already indexed by mask_idx).
    """
    if len(merge_groups) == 0:
        return np.empty(0, dtype=np.float32)
    merged = np.array(
        [masked_weights[g].sum() for g in merge_groups], dtype=np.float32
    )
    if renormalize:
        s = float(merged.sum())
        if s > 0:
            merged = merged / s
    return merged


def per_step_features(merged_w: np.ndarray) -> Dict[str, float]:
    """Compute per-step attention shape features.

    All positional features are normalized to [0, 1] using the merged-word
    axis length so that they are comparable across instructions of
    different length.
    """
    L = int(merged_w.shape[0])
    if L == 0:
        return {
            "peak_pos_norm": float("nan"),
            "centroid_norm": float("nan"),
            "entropy_norm": float("nan"),
            "top1_mass": float("nan"),
            "top3_mass": float("nan"),
            "top5_mass": float("nan"),
        }
    w = merged_w.astype(np.float64)
    s = float(w.sum())
    if s <= 0 or not np.isfinite(s):
        return {
            "peak_pos_norm": float("nan"),
            "centroid_norm": float("nan"),
            "entropy_norm": float("nan"),
            "top1_mass": float("nan"),
            "top3_mass": float("nan"),
            "top5_mass": float("nan"),
        }
    w = w / s

    peak_idx = int(np.argmax(w))
    peak_pos_norm = peak_idx / max(L - 1, 1)

    positions = np.arange(L, dtype=np.float64)
    centroid = float((w * positions).sum())
    centroid_norm = centroid / max(L - 1, 1)

    eps = 1e-12
    H = float(-(w * np.log(w + eps)).sum())
    H_max = math.log(L) if L > 1 else 1.0
    entropy_norm = H / H_max if H_max > 0 else 0.0

    sorted_w = np.sort(w)[::-1]
    top1 = float(sorted_w[0])
    top3 = float(sorted_w[:3].sum())
    top5 = float(sorted_w[:5].sum())

    return {
        "peak_pos_norm": float(peak_pos_norm),
        "centroid_norm": float(centroid_norm),
        "entropy_norm": float(entropy_norm),
        "top1_mass": top1,
        "top3_mass": top3,
        "top5_mass": top5,
    }


# ----------------------------------------------------------------------------
# Per-episode aggregation from a sequence of per-step features
# ----------------------------------------------------------------------------
def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Cheap Spearman rho without scipy. Returns nan if undefined."""
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return float("nan")
    rx = _rankdata(x)
    ry = _rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = math.sqrt(float((rx ** 2).sum()) * float((ry ** 2).sum()))
    if denom <= 0:
        return float("nan")
    return float((rx * ry).sum() / denom)


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average-rank tie handling, scipy.stats.rankdata equivalent."""
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, dtype=np.float64)
    sa = a[order]
    n = a.size
    i = 0
    while i < n:
        j = i + 1
        while j < n and sa[j] == sa[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0  # 1-based
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def aggregate_episode(
    per_step: List[Dict[str, float]],
    instr_word_len: int,
) -> Dict[str, float]:
    """Aggregate per-step features into per-episode metrics."""
    if len(per_step) == 0:
        return {}

    steps = np.arange(len(per_step), dtype=np.float64)
    peak = np.array([d["peak_pos_norm"] for d in per_step], dtype=np.float64)
    centroid = np.array([d["centroid_norm"] for d in per_step], dtype=np.float64)
    entropy = np.array([d["entropy_norm"] for d in per_step], dtype=np.float64)
    top1 = np.array([d["top1_mass"] for d in per_step], dtype=np.float64)
    top3 = np.array([d["top3_mass"] for d in per_step], dtype=np.float64)

    # NaN-safe version: if any step is NaN, drop that step from corr.
    valid = np.isfinite(peak) & np.isfinite(centroid)
    if valid.sum() >= 2:
        sp_peak = _spearman(steps[valid], peak[valid])
        sp_cent = _spearman(steps[valid], centroid[valid])
    else:
        sp_peak = float("nan")
        sp_cent = float("nan")

    # Q1->Q4 mass shift = mean centroid in last half - mean centroid in first half
    if valid.sum() >= 2:
        n_valid = int(valid.sum())
        cv = centroid[valid]
        half = n_valid // 2 if n_valid >= 2 else 1
        first_half = cv[:half]
        last_half = cv[half:]
        if first_half.size > 0 and last_half.size > 0:
            q_shift = float(last_half.mean() - first_half.mean())
        else:
            q_shift = float("nan")
    else:
        q_shift = float("nan")

    # backtrack: number of step-to-step decreases in peak position
    if valid.sum() >= 2:
        pv = peak[valid]
        diffs = np.diff(pv)
        backtracks = int((diffs < -1e-6).sum())
        backtrack_ratio = float(backtracks / max(diffs.size, 1))
    else:
        backtracks = 0
        backtrack_ratio = float("nan")

    # stuck: consecutive same peak position
    if valid.sum() >= 2:
        # In word-index space (not normalized): same peak word twice in a row.
        # Reconstruct word idx from peak_pos_norm * (instr_word_len-1).
        L = max(instr_word_len, 1)
        peak_idx = np.rint(peak[valid] * max(L - 1, 1)).astype(np.int64)
        if peak_idx.size >= 2:
            same = (np.diff(peak_idx) == 0).astype(np.int64)
            stuck_ratio = float(same.mean())
        else:
            stuck_ratio = float("nan")
    else:
        stuck_ratio = float("nan")

    # coverage: fraction of unique merged-word indices that the peak visits
    if valid.sum() >= 1 and instr_word_len > 0:
        L = max(instr_word_len, 1)
        peak_idx = np.rint(peak[valid] * max(L - 1, 1)).astype(np.int64)
        coverage = float(np.unique(peak_idx).size / float(L))
    else:
        coverage = float("nan")

    return {
        "spearman_peak_step": float(sp_peak),
        "spearman_centroid_step": float(sp_cent),
        "q1_to_q4_centroid_shift": float(q_shift),
        "mean_entropy_norm": float(np.nanmean(entropy)) if entropy.size else float("nan"),
        "mean_top1_mass": float(np.nanmean(top1)) if top1.size else float("nan"),
        "mean_top3_mass": float(np.nanmean(top3)) if top3.size else float("nan"),
        "mean_peak_pos_norm": float(np.nanmean(peak)) if peak.size else float("nan"),
        "mean_centroid_norm": float(np.nanmean(centroid)) if centroid.size else float("nan"),
        "backtracks": float(backtracks) if isinstance(backtracks, int) else float("nan"),
        "backtrack_ratio": float(backtrack_ratio),
        "stuck_ratio": float(stuck_ratio),
        "coverage": float(coverage),
        "n_steps": int(len(per_step)),
    }


# ----------------------------------------------------------------------------
# Collector — accumulates per-step data during one rollout, finalizes per ep.
# ----------------------------------------------------------------------------
class TimingCollector:
    """Accumulate timing-attention data for a rollout and emit episode records.

    Use:
        col = TimingCollector(out_dir, task_type, ckpt_tag)
        # at start of rollout (BEFORE the step loop, for every env):
        col.start_episode(env_idx_in_batch, episode_id, scene_id, instr_id,
                          tokens_masked, mask_idx)
        # at every step, AFTER the model forward call:
        col.record_step(env_idx_in_batch, stepk, action_idx,
                        decision_attn=cross_attn_scores,
                        xenc_attn_per_layer=xenc_attn_scores_per_layer)
        # at episode finish (right before pop):
        col.finish_episode(env_idx_in_batch, metrics_dict)

    Then at the end of the eval, call `col.dump()` to write the JSON, and
    optionally `analyze_corpus(col.records, out_dir)` to produce plots.
    """

    def __init__(
        self,
        out_dir: str,
        task_type: str,
        ckpt_tag: str = "",
        save_raw_attentions: bool = False,
    ):
        self.out_dir = out_dir
        self.task_type = task_type
        self.ckpt_tag = ckpt_tag
        self.save_raw_attentions = bool(save_raw_attentions)
        os.makedirs(self.out_dir, exist_ok=True)

        # in-progress episode state, keyed by current batch slot index
        # (slots get reshuffled when envs pause; collector tracks that via
        # external start/finish calls — the trainer is responsible for the
        # bookkeeping)
        self._in_progress: Dict[int, Dict[str, Any]] = {}
        # finalized episode records ready for analysis
        self.records: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    def start_episode(
        self,
        slot: int,
        episode_id: Any,
        scene_id: Any,
        instruction_id: Any,
        tokens_masked: List[str],
        mask_idx: List[int],
        special_tokens: Optional[Sequence[str]] = None,
    ):
        merged_tokens, merge_groups = build_merge_groups(
            tokens_masked, special_tokens=special_tokens
        )
        self._in_progress[slot] = {
            "episode_id": str(episode_id),
            "scene_id": str(scene_id),
            "instruction_id": str(instruction_id) if instruction_id is not None else None,
            "tokens_masked": tokens_masked,
            "mask_idx": list(mask_idx),
            "merged_tokens": merged_tokens,
            "merge_groups": merge_groups,
            # per-step rows
            "decision_per_step": [],     # list of per_step_features dicts
            "xenc_per_step": [],         # list of dicts: layer_idx -> per_step_features
            "actions_per_step": [],
            "raw_decision_rows": [] if self.save_raw_attentions else None,
            "raw_xenc_rows": [] if self.save_raw_attentions else None,
        }

    # ------------------------------------------------------------------
    def record_step(
        self,
        slot: int,
        stepk: int,
        action_idx: int,
        decision_attn: Optional[torch.Tensor],
        xenc_attn_per_layer: Optional[List[torch.Tensor]],
    ):
        st = self._in_progress.get(slot, None)
        if st is None:
            return  # episode not tracked

        mask_idx = st["mask_idx"]
        merge_groups = st["merge_groups"]
        if len(mask_idx) == 0 or len(merge_groups) == 0:
            return

        # ---- Type B: decision-time attention ----
        if decision_attn is not None:
            tok_w = attention_row_for_action(decision_attn, env_idx=slot, query_idx=action_idx)
            if tok_w.size > 0:
                masked_w = tok_w[mask_idx]
                merged_w = merge_subword_weights(masked_w, merge_groups)
                feats = per_step_features(merged_w)
                st["decision_per_step"].append(feats)
                if st["raw_decision_rows"] is not None:
                    st["raw_decision_rows"].append(merged_w.tolist())
            else:
                st["decision_per_step"].append({k: float("nan") for k in
                    ["peak_pos_norm","centroid_norm","entropy_norm","top1_mass","top3_mass","top5_mass"]})
                if st["raw_decision_rows"] is not None:
                    st["raw_decision_rows"].append([])
        else:
            st["decision_per_step"].append({k: float("nan") for k in
                ["peak_pos_norm","centroid_norm","entropy_norm","top1_mass","top3_mass","top5_mass"]})
            if st["raw_decision_rows"] is not None:
                st["raw_decision_rows"].append([])

        # ---- Type A: cross-modal encoder per-layer attention ----
        if xenc_attn_per_layer is not None and len(xenc_attn_per_layer) > 0:
            per_layer: Dict[int, Dict[str, float]] = {}
            per_layer_raw: List[List[float]] = []
            for li, layer_attn in enumerate(xenc_attn_per_layer):
                if layer_attn is None:
                    per_layer[li] = {k: float("nan") for k in
                        ["peak_pos_norm","centroid_norm","entropy_norm","top1_mass","top3_mass","top5_mass"]}
                    per_layer_raw.append([])
                    continue
                tok_w = attention_row_for_action(layer_attn, env_idx=slot, query_idx=action_idx)
                if tok_w.size > 0:
                    masked_w = tok_w[mask_idx]
                    merged_w = merge_subword_weights(masked_w, merge_groups)
                    per_layer[li] = per_step_features(merged_w)
                    per_layer_raw.append(merged_w.tolist())
                else:
                    per_layer[li] = {k: float("nan") for k in
                        ["peak_pos_norm","centroid_norm","entropy_norm","top1_mass","top3_mass","top5_mass"]}
                    per_layer_raw.append([])
            st["xenc_per_step"].append(per_layer)
            if st["raw_xenc_rows"] is not None:
                st["raw_xenc_rows"].append(per_layer_raw)
        else:
            st["xenc_per_step"].append({})
            if st["raw_xenc_rows"] is not None:
                st["raw_xenc_rows"].append([])

        st["actions_per_step"].append(int(action_idx))

    # ------------------------------------------------------------------
    def finish_episode(self, slot: int, metrics: Dict[str, Any]):
        st = self._in_progress.pop(slot, None)
        if st is None:
            return

        instr_word_len = len(st["merged_tokens"])

        # Aggregate decision-time features
        decision_agg = aggregate_episode(st["decision_per_step"], instr_word_len)

        # Aggregate xenc features per layer (transpose layer dim)
        xenc_layers: Dict[int, List[Dict[str, float]]] = defaultdict(list)
        for step_dict in st["xenc_per_step"]:
            for li, feats in step_dict.items():
                xenc_layers[li].append(feats)
        xenc_agg_per_layer: Dict[str, Dict[str, float]] = {}
        for li, lst in xenc_layers.items():
            xenc_agg_per_layer[str(li)] = aggregate_episode(lst, instr_word_len)

        record = {
            "episode_id": st["episode_id"],
            "scene_id": st["scene_id"],
            "instruction_id": st["instruction_id"],
            "task_type": self.task_type,
            "ckpt_tag": self.ckpt_tag,
            "instr_word_len": int(instr_word_len),
            "instr_token_len": int(len(st["mask_idx"])),
            "n_steps": int(len(st["actions_per_step"])),
            "metrics": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                        for k, v in metrics.items()},
            "decision_agg": decision_agg,
            "xenc_agg_per_layer": xenc_agg_per_layer,
            # per-step features kept for paper figures
            "decision_per_step": st["decision_per_step"],
            "xenc_per_step": st["xenc_per_step"],
            "actions_per_step": st["actions_per_step"],
            "merged_tokens": st["merged_tokens"],
        }
        if self.save_raw_attentions:
            record["raw_decision_rows"] = st["raw_decision_rows"]
            record["raw_xenc_rows"] = st["raw_xenc_rows"]

        self.records.append(record)

    # ------------------------------------------------------------------
    def shift_slots(self, removed_slot: int):
        """Mirror env-pause bookkeeping: slot indices above `removed_slot`
        each shift down by 1 in the next batch. Call this AFTER finish_episode
        for the removed env."""
        new_map: Dict[int, Dict[str, Any]] = {}
        for s, v in self._in_progress.items():
            if s < removed_slot:
                new_map[s] = v
            elif s == removed_slot:
                continue  # should already be popped by finish_episode
            else:
                new_map[s - 1] = v
        self._in_progress = new_map

    # ------------------------------------------------------------------
    def dump(self, filename: Optional[str] = None) -> str:
        if filename is None:
            filename = f"timing_records_{self.task_type}_{self.ckpt_tag}.json"
        path = os.path.join(self.out_dir, filename)
        with open(path, "w") as f:
            json.dump(self.records, f, indent=2, default=_json_default)
        return path


def _json_default(o: Any):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ----------------------------------------------------------------------------
# Group-level analyses
# ----------------------------------------------------------------------------
def _safe_array(records: List[Dict[str, Any]], path: List[Any]) -> np.ndarray:
    """Pull a scalar field from each record; missing -> nan."""
    out = []
    for r in records:
        cur: Any = r
        ok = True
        for p in path:
            if isinstance(cur, dict) and p in cur:
                cur = cur[p]
            else:
                ok = False
                break
        if ok and isinstance(cur, (int, float)):
            out.append(float(cur))
        elif ok and isinstance(cur, str):
            try:
                out.append(float(cur))
            except Exception:
                out.append(float("nan"))
        else:
            out.append(float("nan"))
    return np.array(out, dtype=np.float64)


def _mannwhitney_u(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Mann-Whitney U test (two-sided) without scipy.

    Returns (U, z, p_two_sided). NaNs are dropped from each group.
    Uses normal approximation with tie correction.
    """
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    n1, n2 = x.size, y.size
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan"), float("nan")

    combined = np.concatenate([x, y])
    ranks = _rankdata(combined)
    R1 = float(ranks[:n1].sum())
    U1 = R1 - n1 * (n1 + 1) / 2.0
    U2 = n1 * n2 - U1
    U = min(U1, U2)

    mu = n1 * n2 / 2.0
    # tie correction
    _, counts = np.unique(combined, return_counts=True)
    ties_term = float(((counts ** 3 - counts).sum())) / (n1 + n2) / max((n1 + n2 - 1), 1)
    sigma2 = (n1 * n2 / 12.0) * ((n1 + n2 + 1) - ties_term)
    if sigma2 <= 0:
        return float(U), float("nan"), float("nan")
    sigma = math.sqrt(sigma2)
    z = (U1 - mu) / sigma
    p_two = 2.0 * (1.0 - _norm_cdf(abs(z)))
    return float(U), float(z), float(p_two)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta effect size in [-1, 1]."""
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if x.size == 0 or y.size == 0:
        return float("nan")
    # O(n*m) is fine for our N (~hundreds to ~few thousand)
    gt = 0
    lt = 0
    for xi in x:
        gt += int((xi > y).sum())
        lt += int((xi < y).sum())
    n = float(x.size * y.size)
    return float((gt - lt) / n) if n > 0 else float("nan")


def _group_compare(
    records: List[Dict[str, Any]],
    group_mask: np.ndarray,
    metric_paths: Dict[str, List[Any]],
    label_a: str,
    label_b: str,
) -> Dict[str, Dict[str, Any]]:
    """For each metric, run Mann-Whitney U + Cliff's delta between
    `mask=True` (label_a) and `mask=False` (label_b)."""
    results: Dict[str, Dict[str, Any]] = {}
    for name, path in metric_paths.items():
        vals = _safe_array(records, path)
        ax = vals[group_mask]
        bx = vals[~group_mask]
        U, z, p = _mannwhitney_u(ax, bx)
        delta = _cliffs_delta(ax, bx)
        results[name] = {
            f"mean_{label_a}": float(np.nanmean(ax)) if ax.size else float("nan"),
            f"mean_{label_b}": float(np.nanmean(bx)) if bx.size else float("nan"),
            f"std_{label_a}": float(np.nanstd(ax)) if ax.size else float("nan"),
            f"std_{label_b}": float(np.nanstd(bx)) if bx.size else float("nan"),
            f"n_{label_a}": int(np.isfinite(ax).sum()),
            f"n_{label_b}": int(np.isfinite(bx).sum()),
            "U": U,
            "z": z,
            "p_value": p,
            "cliffs_delta": delta,
        }
    return results


# Default metric set used in every comparison (decision-time attention only).
DECISION_METRICS = {
    "spearman_peak_step":     ["decision_agg", "spearman_peak_step"],
    "spearman_centroid_step": ["decision_agg", "spearman_centroid_step"],
    "q1_to_q4_centroid_shift":["decision_agg", "q1_to_q4_centroid_shift"],
    "mean_entropy_norm":      ["decision_agg", "mean_entropy_norm"],
    "mean_top1_mass":         ["decision_agg", "mean_top1_mass"],
    "mean_top3_mass":         ["decision_agg", "mean_top3_mass"],
    "backtrack_ratio":        ["decision_agg", "backtrack_ratio"],
    "stuck_ratio":            ["decision_agg", "stuck_ratio"],
    "coverage":               ["decision_agg", "coverage"],
}


def analyze_corpus(
    records: List[Dict[str, Any]],
    out_dir: str,
    primary_success_field: str = "success",
    sdtw_field: str = "sdtw",
    spl_field: str = "spl",
    make_plots: bool = True,
) -> Dict[str, Any]:
    """Run all six group analyses + summary stats and write JSON + plots."""
    os.makedirs(out_dir, exist_ok=True)
    summary: Dict[str, Any] = {}

    if len(records) == 0:
        with open(os.path.join(out_dir, "timing_analysis.json"), "w") as f:
            json.dump({"warning": "no records"}, f, indent=2)
        return summary

    # ------------------------------------------------------------------
    # 1) Overall summary (corpus-wide means over decision-time)
    # ------------------------------------------------------------------
    overall: Dict[str, Any] = {}
    for name, path in DECISION_METRICS.items():
        vals = _safe_array(records, path)
        overall[name] = {
            "mean": float(np.nanmean(vals)) if vals.size else float("nan"),
            "median": float(np.nanmedian(vals)) if vals.size else float("nan"),
            "std": float(np.nanstd(vals)) if vals.size else float("nan"),
            "n": int(np.isfinite(vals).sum()),
        }
    overall["n_episodes"] = len(records)
    summary["overall"] = overall

    # ------------------------------------------------------------------
    # 2) Success vs Fail (decision-time)
    # ------------------------------------------------------------------
    succ = _safe_array(records, ["metrics", primary_success_field])
    succ_mask = succ >= 0.5
    summary["success_vs_fail"] = _group_compare(
        records, succ_mask, DECISION_METRICS, "success", "fail"
    )

    # ------------------------------------------------------------------
    # 3) Short vs Long instruction (median split on instr_word_len)
    # ------------------------------------------------------------------
    instr_lens = np.array([r.get("instr_word_len", 0) for r in records], dtype=np.float64)
    if instr_lens.size > 0 and np.isfinite(instr_lens).any():
        med_len = float(np.median(instr_lens[np.isfinite(instr_lens)]))
        long_mask = instr_lens > med_len
        summary["long_vs_short_instruction"] = _group_compare(
            records, long_mask, DECISION_METRICS, "long_instr", "short_instr"
        )
        summary["long_vs_short_instruction"]["_split_median_word_len"] = med_len

    # ------------------------------------------------------------------
    # 4) Long vs Short episode (median split on n_steps)
    # ------------------------------------------------------------------
    ep_lens = np.array([r.get("n_steps", 0) for r in records], dtype=np.float64)
    if ep_lens.size > 0 and np.isfinite(ep_lens).any():
        med_ep = float(np.median(ep_lens[np.isfinite(ep_lens)]))
        long_ep_mask = ep_lens > med_ep
        summary["long_vs_short_episode"] = _group_compare(
            records, long_ep_mask, DECISION_METRICS, "long_episode", "short_episode"
        )
        summary["long_vs_short_episode"]["_split_median_steps"] = med_ep

    # ------------------------------------------------------------------
    # 5) Per-layer (xenc): mean spearman_peak_step by layer
    # ------------------------------------------------------------------
    layer_summary: Dict[str, Dict[str, float]] = {}
    # determine layer set from first record
    layer_ids = set()
    for r in records:
        for lid in r.get("xenc_agg_per_layer", {}).keys():
            layer_ids.add(str(lid))
    for lid in sorted(layer_ids, key=lambda x: int(x) if x.isdigit() else x):
        per_layer_metrics: Dict[str, float] = {}
        for name in DECISION_METRICS:
            vals = []
            for r in records:
                d = r.get("xenc_agg_per_layer", {}).get(lid, {})
                v = d.get(name, float("nan"))
                if isinstance(v, (int, float)) and np.isfinite(v):
                    vals.append(float(v))
            if vals:
                per_layer_metrics[f"mean_{name}"] = float(np.mean(vals))
                per_layer_metrics[f"median_{name}"] = float(np.median(vals))
                per_layer_metrics[f"n_{name}"] = int(len(vals))
        layer_summary[f"layer_{lid}"] = per_layer_metrics
    summary["per_layer_xenc"] = layer_summary

    # ------------------------------------------------------------------
    # 6) SR-SPL gap subgroup: success but inefficient (success=1, spl<median)
    # ------------------------------------------------------------------
    spl = _safe_array(records, ["metrics", spl_field])
    if np.isfinite(spl).any() and succ.size:
        finite = np.isfinite(spl) & np.isfinite(succ)
        if finite.sum() > 4:
            med_spl = float(np.median(spl[finite & succ_mask])) if (finite & succ_mask).any() else float("nan")
            ineff_mask = (succ_mask) & np.isfinite(spl) & (spl < med_spl)
            eff_mask = (succ_mask) & np.isfinite(spl) & (spl >= med_spl)
            # compare ineff (label_a) vs eff
            mask = ineff_mask  # True = inefficient successful
            # but _group_compare splits on True/False over the WHOLE list,
            # and we want to restrict to only succ_mask. Build a sub-list.
            sub_records = [r for r, m in zip(records, succ_mask) if m]
            sub_spl = spl[succ_mask]
            sub_med_spl = float(np.nanmedian(sub_spl)) if sub_spl.size else float("nan")
            sub_ineff_mask = sub_spl < sub_med_spl
            summary["inefficient_vs_efficient_success"] = _group_compare(
                sub_records, sub_ineff_mask, DECISION_METRICS, "inefficient_succ", "efficient_succ"
            )
            summary["inefficient_vs_efficient_success"]["_split_median_spl_among_success"] = sub_med_spl

    # ------------------------------------------------------------------
    # 7) Decision vs xenc-final-layer agreement (sanity check)
    # ------------------------------------------------------------------
    if layer_ids:
        last_lid = sorted(layer_ids, key=lambda x: int(x) if x.isdigit() else x)[-1]
        agree_records = []
        for r in records:
            d_peak = r.get("decision_agg", {}).get("mean_peak_pos_norm", float("nan"))
            x_peak = r.get("xenc_agg_per_layer", {}).get(last_lid, {}).get("mean_peak_pos_norm", float("nan"))
            if np.isfinite(d_peak) and np.isfinite(x_peak):
                agree_records.append((d_peak, x_peak))
        if agree_records:
            arr = np.array(agree_records, dtype=np.float64)
            corr = _spearman(arr[:, 0], arr[:, 1])
            summary["decision_vs_xenc_last_layer_agreement"] = {
                "spearman_mean_peak": float(corr),
                "n": len(agree_records),
                "last_layer_id": last_lid,
            }

    # ------------------------------------------------------------------
    # Dump JSON
    # ------------------------------------------------------------------
    json_path = os.path.join(out_dir, "timing_analysis.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, default=_json_default)

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    if make_plots:
        try:
            _make_plots(records, summary, out_dir)
        except Exception as e:
            warnings.warn(f"timing_diagnostic_v2: plotting failed: {e}")

    return summary


def _make_plots(records, summary, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---- Figure 1: distribution of spearman_peak_step, success vs fail ----
    sp_peak = _safe_array(records, ["decision_agg", "spearman_peak_step"])
    succ = _safe_array(records, ["metrics", "success"])
    s_mask = succ >= 0.5

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(-1, 1, 31)
    if s_mask.any():
        ax.hist(sp_peak[s_mask & np.isfinite(sp_peak)], bins=bins, alpha=0.55, label="success", color="#2a9d8f")
    if (~s_mask).any():
        ax.hist(sp_peak[(~s_mask) & np.isfinite(sp_peak)], bins=bins, alpha=0.55, label="fail", color="#e76f51")
    ax.axvline(0.0, color="k", lw=0.5, ls="--")
    ax.set_xlabel("Spearman(peak_pos, step)")
    ax.set_ylabel("# episodes")
    ax.set_title("Decision-time monotonicity: success vs fail")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_spearman_success_vs_fail.png"), dpi=200)
    plt.close(fig)

    # ---- Figure 2: mean_entropy distribution, success vs fail ----
    ent = _safe_array(records, ["decision_agg", "mean_entropy_norm"])
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 31)
    if s_mask.any():
        ax.hist(ent[s_mask & np.isfinite(ent)], bins=bins, alpha=0.55, label="success", color="#2a9d8f")
    if (~s_mask).any():
        ax.hist(ent[(~s_mask) & np.isfinite(ent)], bins=bins, alpha=0.55, label="fail", color="#e76f51")
    ax.set_xlabel("Mean attention entropy (0=sharp, 1=uniform)")
    ax.set_ylabel("# episodes")
    ax.set_title("Attention sharpness: success vs fail")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_entropy_success_vs_fail.png"), dpi=200)
    plt.close(fig)

    # ---- Figure 3: per-layer xenc spearman bar chart ----
    layers = []
    means = []
    for k, v in summary.get("per_layer_xenc", {}).items():
        layers.append(k)
        means.append(v.get("mean_spearman_peak_step", float("nan")))
    if layers:
        # +1 entry for decision-time
        layers.append("decision")
        means.append(summary.get("overall", {}).get("spearman_peak_step", {}).get("mean", float("nan")))

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(range(len(layers)), means, color=["#264653"] * (len(layers) - 1) + ["#e9c46a"])
        ax.set_xticks(range(len(layers)))
        ax.set_xticklabels(layers, rotation=30, ha="right")
        ax.axhline(0.0, color="k", lw=0.5, ls="--")
        ax.set_ylabel("Mean Spearman(peak_pos, step)")
        ax.set_title("Where in the network does instruction timing emerge?")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig3_per_layer_spearman.png"), dpi=200)
        plt.close(fig)

    # ---- Figure 4: scatter spearman vs sdtw ----
    sdtw = _safe_array(records, ["metrics", "sdtw"])
    fig, ax = plt.subplots(figsize=(7, 4))
    finite = np.isfinite(sp_peak) & np.isfinite(sdtw)
    ax.scatter(sp_peak[finite], sdtw[finite], s=8, alpha=0.4, color="#1d3557")
    ax.set_xlabel("Spearman(peak_pos, step)")
    ax.set_ylabel("sDTW")
    ax.set_title("Per-episode: timing vs sDTW")
    ax.axvline(0.0, color="k", lw=0.5, ls="--")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_spearman_vs_sdtw.png"), dpi=200)
    plt.close(fig)

    # ---- Figure 5: efficient vs inefficient success (entropy) ----
    spl = _safe_array(records, ["metrics", "spl"])
    s_finite = s_mask & np.isfinite(spl) & np.isfinite(ent)
    if s_finite.any():
        med_spl = float(np.median(spl[s_finite]))
        ineff = s_finite & (spl < med_spl)
        eff = s_finite & (spl >= med_spl)
        fig, ax = plt.subplots(figsize=(7, 4))
        bins = np.linspace(0, 1, 31)
        if ineff.any():
            ax.hist(ent[ineff], bins=bins, alpha=0.55, label="inefficient success", color="#f4a261")
        if eff.any():
            ax.hist(ent[eff], bins=bins, alpha=0.55, label="efficient success", color="#2a9d8f")
        ax.set_xlabel("Mean attention entropy")
        ax.set_ylabel("# episodes")
        ax.set_title("SR-SPL gap subgroup: attention sharpness")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig5_entropy_efficient_vs_inefficient.png"), dpi=200)
        plt.close(fig)
