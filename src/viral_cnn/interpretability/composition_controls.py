"""Composition-controlled first-layer motif perturbation experiment engine.

Implements the Note 41 experimental extension with:
- Full unique first-layer consensus motif inventory (all 64 filters, use_abs=False)
- Deterministic stratified fragment sampling (incremental hash priority, seed=42)
- Shared forward-strand occurrence index across models
- Five control strategies (C0 Uniform, C1 GC exact/relaxed, C2 Complexity exact/relaxed + Shannon,
  C3 Joint GC+Complexity exact/relaxed, C4 Mononucleotide exact) with explicit exact/relaxed/unavailable audit
- Order-independent SHA-256 derived mandatory substitutions (offsets in {1,2,3}^7 mod 4) sharing
  pattern perturbations across controls
- Batched inference with baseline caching, checkpointing, and deterministic resume
- Strategy-specific and common-eligible-population paired statistics (Wilcoxon, BH-FDR,
  direct paired control difference tests, species-grouped bootstrap CIs, descriptive categories)
- Complete 13-artifact reproducible output contract and strict smoke-test isolation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import time
import tracemalloc
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from viral_cnn.interpretability.motifs import (
    BASES,
    BASE_TO_IDX,
    _overlaps_any,
    compute_wilcoxon_signed_rank,
    extract_first_layer_motifs,
    hash_mutation_offsets,
    multipletests_fdr_bh,
    perturb_region_with_offsets,
    scan_motif_occurrences,
)
from viral_cnn.notebook_runtime import file_identity, get_git_commit, get_library_versions

PROTOCOL_ID = "c08_composition_controlled_motifs_v1"

DEFAULT_CONTROL_STRATEGIES: Tuple[str, ...] = (
    "uniform_random",
    "gc_exact",
    "gc_relaxed",
    "complexity_exact",
    "complexity_relaxed",
    "joint_gc_complexity_exact",
    "joint_gc_complexity_relaxed",
    "mononucleotide_exact",
)

PRIMARY_CONTROLS: Tuple[str, ...] = (
    "uniform_random",
    "gc_exact",
    "complexity_exact",
    "joint_gc_complexity_exact",
)

PROFILE_FRAGMENT_COUNTS: Dict[str, Optional[int]] = {
    "smoke": 64,
    "pilot": 2048,
    "extended": 50000,
    "large": 200000,
    "full": None,
}

REQUIRED_ARTIFACTS: Tuple[str, ...] = (
    "manifest.json",
    "motif_inventory.csv",
    "sample_selection.parquet",
    "motif_occurrence_summary.parquet",
    "control_eligibility.parquet",
    "control_matching_summary.csv",
    "sequence_motif_effects.parquet",
    "motif_perturbation_summary.csv",
    "paired_control_comparison.csv",
    "statistical_validation.csv",
    "sampling_sensitivity.csv",
    "computational_profile.json",
    "execution_report.md",
)


# ---------------------------------------------------------------------------
# 1. Sequence properties & deterministic hashing
# ---------------------------------------------------------------------------

def sequence_properties(seq_str: str) -> Dict[str, Any]:
    """Compute GC, mononucleotide counts, max homopolymer run, and Shannon entropy (bits)."""
    k = len(seq_str)
    counts = Counter(seq_str)
    c_a = counts.get("A", 0)
    c_c = counts.get("C", 0)
    c_g = counts.get("G", 0)
    c_t = counts.get("T", 0)
    gc_count = c_c + c_g
    gc_content = gc_count / k if k > 0 else 0.0
    runs = [len(m.group(0)) for m in re.finditer(r"(.)\1*", seq_str)] if k > 0 else [0]
    max_run = max(runs) if runs else 0
    probs = [cnt / k for cnt in (c_a, c_c, c_g, c_t) if cnt > 0] if k > 0 else []
    entropy_bits = float(-sum(p * math.log2(p) for p in probs)) if probs else 0.0
    n_distinct = sum(1 for cnt in (c_a, c_c, c_g, c_t) if cnt > 0)
    return {
        "gc_count": int(gc_count),
        "gc_content": float(gc_content),
        "count_A": int(c_a),
        "count_C": int(c_c),
        "count_G": int(c_g),
        "count_T": int(c_t),
        "max_homopolymer_run": int(max_run),
        "shannon_entropy_bits": float(entropy_bits),
        "n_distinct_bases": int(n_distinct),
    }


def _tokens_to_str(tokens: Sequence[int]) -> str:
    return "".join(BASES[int(b)] if 0 <= int(b) < 4 else "N" for b in tokens)


def deterministic_seed_from_key(*parts: Any) -> int:
    """Derive a stable 63-bit integer seed independent of execution order or workers."""
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


def derive_mutation_offsets(
    global_seed: int,
    fragment_id: str,
    motif: str,
    repeat_idx: int,
    k: int = 7,
) -> Tuple[torch.Tensor, int, str]:
    """Deterministically sample mandatory substitution offsets delta in {1, 2, 3}^k."""
    derived_seed = deterministic_seed_from_key("offsets", global_seed, fragment_id, motif, repeat_idx)
    rng = np.random.default_rng(derived_seed)
    offsets_np = rng.integers(1, 4, size=k, dtype=np.int64)
    offsets = torch.from_numpy(offsets_np)
    return offsets, derived_seed, hash_mutation_offsets(offsets)


# ---------------------------------------------------------------------------
# 2. Motif inventory (Section 4)
# ---------------------------------------------------------------------------

def build_motif_inventory(models_dict: Dict[str, nn.Module]) -> pd.DataFrame:
    """Extract all 64 first-layer signed-weight consensus 7-mers per model with full metadata."""
    rows: List[Dict[str, Any]] = []
    for model_name, model in models_dict.items():
        actual = getattr(model, "_orig_mod", model)
        conv_layer = getattr(actual, "conv1", None)
        if conv_layer is None or not isinstance(conv_layer, nn.Conv1d):
            raise AttributeError(f"Model {model_name} has no first-layer nn.Conv1d named conv1")
        weights = conv_layer.weight.detach().cpu().numpy()  # (64, 4, 7)
        all_motifs = [
            "".join(BASES[int(np.argmax(weights[f, :, pos]))] for pos in range(weights.shape[2]))
            for f in range(weights.shape[0])
        ]
        # Cross-verify exact consistency with canonical extract_first_layer_motifs
        canonical_counts = extract_first_layer_motifs(model, consensus_rule="max_positive")
        counts = Counter(all_motifs)
        assert dict(counts) == dict(canonical_counts), "Per-filter extraction diverged from extract_first_layer_motifs"

        unique_order = list(dict.fromkeys(all_motifs))
        motif_to_uid = {m: f"{model_name}::M{idx:02d}" for idx, m in enumerate(unique_order)}
        for filter_idx, motif in enumerate(all_motifs):
            props = sequence_properties(motif)
            rows.append({
                "model_name": model_name,
                "filter_index": int(filter_idx),
                "consensus_motif": motif,
                "unique_motif_id": motif_to_uid[motif],
                "is_first_occurrence": filter_idx == all_motifs.index(motif),
                "n_filters_same_consensus": int(counts[motif]),
                **props,
            })
    return pd.DataFrame(rows)


def unique_motifs_by_model(inventory_df: pd.DataFrame) -> Dict[str, List[str]]:
    """Return deduplicated motif list per model in deterministic filter order."""
    out: Dict[str, List[str]] = {}
    for model_name, grp in inventory_df.groupby("model_name", sort=False):
        out[str(model_name)] = list(dict.fromkeys(grp["consensus_motif"].tolist()))
    return out


# ---------------------------------------------------------------------------
# 3. Stratified reproducible fragment sampling (Section 5)
# ---------------------------------------------------------------------------

def sample_fragments_stratified(
    fragment_ids: Sequence[str],
    species_labels: Sequence[int],
    max_fragments: Optional[int],
    seed: int = 42,
) -> np.ndarray:
    """Deterministic, species-balanced sampling supporting incremental expansion.

    Assigns each fragment a deterministic SHA-256 priority within its species stratum,
    then round-robins across species (ordered by deterministic species hash) so that
    smaller budgets are exact prefixes of larger budgets while maximizing species coverage.
    """
    n_total = len(fragment_ids)
    if max_fragments is None or max_fragments >= n_total:
        return np.arange(n_total, dtype=np.intp)
    if max_fragments <= 0:
        return np.array([], dtype=np.intp)

    by_species: Dict[int, List[Tuple[int, int]]] = {}
    for idx, (fid, sp) in enumerate(zip(fragment_ids, species_labels)):
        prio = deterministic_seed_from_key("frag_prio", seed, fid)
        by_species.setdefault(int(sp), []).append((prio, idx))

    for sp in by_species:
        by_species[sp].sort(key=lambda t: t[0])

    ordered_species = sorted(
        by_species.keys(),
        key=lambda sp: deterministic_seed_from_key("species_order", seed, sp),
    )

    selected: List[int] = []
    round_idx = 0
    while len(selected) < max_fragments:
        added_this_round = False
        for sp in ordered_species:
            bucket = by_species[sp]
            if round_idx < len(bucket):
                selected.append(bucket[round_idx][1])
                added_this_round = True
                if len(selected) >= max_fragments:
                    break
        if not added_this_round:
            break
        round_idx += 1

    return np.sort(np.array(selected, dtype=np.intp))


# ---------------------------------------------------------------------------
# 4. Control matching strategies C0..C4 (Sections 7, 8, 9)
# ---------------------------------------------------------------------------

@dataclass
class ControlMatchResult:
    strategy: str
    start: Optional[int]
    match_quality: str  # "exact", "relaxed", "unavailable"
    n_candidates_total: int
    n_eligible_for_strategy: int
    gc_diff: int = -1
    complexity_diff: int = -1
    shannon_diff: float = float("nan")


def enumerate_non_overlapping_canonical_windows(
    seq_tokens: np.ndarray,
    motif_starts: Sequence[int],
    k: int = 7,
) -> List[Tuple[int, str, Dict[str, Any]]]:
    """Return all canonical (A/C/G/T only) k-bp windows not overlapping any motif occurrence."""
    L = len(seq_tokens)
    if L < k:
        return []
    starts_list = list(motif_starts)
    valid_windows: List[Tuple[int, str, Dict[str, Any]]] = []
    for s in range(L - k + 1):
        if _overlaps_any(s, starts_list, k):
            continue
        seg = seq_tokens[s : s + k]
        if np.any((seg < 0) | (seg >= 4)):
            continue
        seg_str = _tokens_to_str(seg)
        valid_windows.append((s, seg_str, sequence_properties(seg_str)))
    return valid_windows


def match_control_for_strategy(
    query_motif: str,
    candidate_windows: Sequence[Tuple[int, str, Dict[str, Any]]],
    strategy: str,
    rng: np.random.Generator,
    shannon_tol: float = 0.1,
) -> ControlMatchResult:
    """Select one control window under a strict, documented control strategy.

    Never silently returns an unmatched control when no eligible candidate exists.
    """
    n_total = len(candidate_windows)
    if n_total == 0:
        return ControlMatchResult(
            strategy=strategy,
            start=None,
            match_quality="unavailable",
            n_candidates_total=0,
            n_eligible_for_strategy=0,
        )

    q_props = sequence_properties(query_motif)
    q_gc = q_props["gc_count"]
    q_run = q_props["max_homopolymer_run"]
    q_ent = q_props["shannon_entropy_bits"]
    q_comp = (q_props["count_A"], q_props["count_C"], q_props["count_G"], q_props["count_T"])

    def _pick(pool: List[Tuple[int, str, Dict[str, Any]]], quality: str) -> ControlMatchResult:
        chosen_idx = int(rng.integers(0, len(pool)))
        s, _, props = pool[chosen_idx]
        return ControlMatchResult(
            strategy=strategy,
            start=int(s),
            match_quality=quality,
            n_candidates_total=n_total,
            n_eligible_for_strategy=len(pool),
            gc_diff=abs(props["gc_count"] - q_gc),
            complexity_diff=abs(props["max_homopolymer_run"] - q_run),
            shannon_diff=abs(props["shannon_entropy_bits"] - q_ent),
        )

    if strategy == "uniform_random":
        return _pick(list(candidate_windows), "exact")

    if strategy == "gc_exact":
        exact = [w for w in candidate_windows if abs(w[2]["gc_count"] - q_gc) == 0]
        return _pick(exact, "exact") if exact else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    if strategy == "gc_relaxed":
        exact = [w for w in candidate_windows if abs(w[2]["gc_count"] - q_gc) == 0]
        if exact:
            return _pick(exact, "exact")
        relaxed = [w for w in candidate_windows if abs(w[2]["gc_count"] - q_gc) == 1]
        return _pick(relaxed, "relaxed") if relaxed else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    if strategy == "complexity_exact":
        exact = [w for w in candidate_windows if abs(w[2]["max_homopolymer_run"] - q_run) == 0]
        return _pick(exact, "exact") if exact else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    if strategy == "complexity_relaxed":
        exact = [w for w in candidate_windows if abs(w[2]["max_homopolymer_run"] - q_run) == 0]
        if exact:
            return _pick(exact, "exact")
        relaxed = [w for w in candidate_windows if abs(w[2]["max_homopolymer_run"] - q_run) == 1]
        return _pick(relaxed, "relaxed") if relaxed else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    if strategy == "shannon_matched":
        exact = [w for w in candidate_windows if abs(w[2]["shannon_entropy_bits"] - q_ent) <= shannon_tol]
        return _pick(exact, "exact") if exact else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    if strategy == "joint_gc_complexity_exact":
        exact = [
            w for w in candidate_windows
            if abs(w[2]["gc_count"] - q_gc) == 0 and abs(w[2]["max_homopolymer_run"] - q_run) == 0
        ]
        return _pick(exact, "exact") if exact else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    if strategy == "joint_gc_complexity_relaxed":
        exact = [
            w for w in candidate_windows
            if abs(w[2]["gc_count"] - q_gc) == 0 and abs(w[2]["max_homopolymer_run"] - q_run) == 0
        ]
        if exact:
            return _pick(exact, "exact")
        relaxed = [
            w for w in candidate_windows
            if abs(w[2]["gc_count"] - q_gc) <= 1 and abs(w[2]["max_homopolymer_run"] - q_run) <= 1
        ]
        return _pick(relaxed, "relaxed") if relaxed else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    if strategy == "mononucleotide_exact":
        # Must have identical A/C/G/T counts AND NOT equal the motif itself.
        # For homopolymers (e.g. GGGGGGG), no distinct window can share exact composition -> unavailable.
        exact = [
            w for w in candidate_windows
            if w[1] != query_motif
            and (w[2]["count_A"], w[2]["count_C"], w[2]["count_G"], w[2]["count_T"]) == q_comp
        ]
        return _pick(exact, "exact") if exact else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    raise ValueError(f"Unknown control strategy: {strategy}")


# ---------------------------------------------------------------------------
# 5. Occurrence index & mandatory control availability audit (Sections 6, 9)
# ---------------------------------------------------------------------------

def _precompute_fragment_windows(
    seq_tokens: np.ndarray,
    k: int = 7,
    need_shannon: bool = False,
) -> Dict[str, np.ndarray]:
    """Precompute canonical validity, A/C/G/T counts, GC, max_run, and base-4 code once per fragment."""
    L = len(seq_tokens)
    n_w = max(0, L - k + 1)
    if n_w == 0:
        empty_i = np.empty(0, dtype=np.int8)
        return {
            "n_w": np.int64(0),
            "valid": np.empty(0, dtype=bool),
            "c_a": empty_i, "c_c": empty_i, "c_g": empty_i, "c_t": empty_i,
            "gc": empty_i, "max_run": empty_i,
            "code": np.empty(0, dtype=np.int32),
            "entropy": np.empty(0, dtype=np.float32),
        }

    windows = np.lib.stride_tricks.sliding_window_view(seq_tokens, k)  # (n_w, k)
    valid = np.all((windows >= 0) & (windows < 4), axis=1)
    c_a = np.sum(windows == 0, axis=1, dtype=np.int8)
    c_c = np.sum(windows == 1, axis=1, dtype=np.int8)
    c_g = np.sum(windows == 2, axis=1, dtype=np.int8)
    c_t = np.sum(windows == 3, axis=1, dtype=np.int8)
    gc = (c_c + c_g).astype(np.int8)

    cur_run = np.ones(n_w, dtype=np.int8)
    max_run = np.ones(n_w, dtype=np.int8)
    for j in range(1, k):
        same = windows[:, j] == windows[:, j - 1]
        cur_run = np.where(same, cur_run + 1, 1)
        max_run = np.maximum(max_run, cur_run)

    # Base-4 integer encoding for fast exact-motif inequality check in mononucleotide_exact
    safe_w = np.where(valid[:, None], windows, 0).astype(np.int32)
    powers = (4 ** np.arange(k - 1, -1, -1, dtype=np.int32))
    code = safe_w @ powers

    if need_shannon:
        ent = np.zeros(n_w, dtype=np.float32)
        for cnt in (c_a, c_c, c_g, c_t):
            p = cnt.astype(np.float32) / float(k)
            nz = p > 0
            ent[nz] -= p[nz] * np.log2(p[nz])
    else:
        ent = np.empty(0, dtype=np.float32)

    return {
        "n_w": np.int64(n_w),
        "valid": valid,
        "c_a": c_a, "c_c": c_c, "c_g": c_g, "c_t": c_t,
        "gc": gc, "max_run": max_run, "code": code, "entropy": ent,
    }


def _motif_to_base4_code(motif: str) -> int:
    code = 0
    for ch in motif:
        code = (code << 2) | BASE_TO_IDX[ch]
    return code


def _match_control_vectorized(
    q_props: Dict[str, Any],
    q_code: int,
    fw: Dict[str, np.ndarray],
    allowed: np.ndarray,
    n_total: int,
    strategy: str,
    rng: np.random.Generator,
    shannon_tol: float = 0.1,
) -> ControlMatchResult:
    """Vectorized NumPy control matching strictly equivalent to match_control_for_strategy."""
    if n_total == 0:
        return ControlMatchResult(strategy, None, "unavailable", 0, 0)

    q_gc = q_props["gc_count"]
    q_run = q_props["max_homopolymer_run"]
    q_ent = q_props["shannon_entropy_bits"]

    def _pick(indices: np.ndarray, quality: str) -> ControlMatchResult:
        s = int(indices[int(rng.integers(0, len(indices)))])
        return ControlMatchResult(
            strategy=strategy,
            start=s,
            match_quality=quality,
            n_candidates_total=n_total,
            n_eligible_for_strategy=int(len(indices)),
            gc_diff=abs(int(fw["gc"][s]) - q_gc),
            complexity_diff=abs(int(fw["max_run"][s]) - q_run),
            shannon_diff=abs(float(fw["entropy"][s]) - q_ent) if len(fw["entropy"]) else float("nan"),
        )

    if strategy == "uniform_random":
        return _pick(np.flatnonzero(allowed), "exact")

    if strategy == "gc_exact":
        idx = np.flatnonzero(allowed & (fw["gc"] == q_gc))
        return _pick(idx, "exact") if len(idx) else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    if strategy == "gc_relaxed":
        idx = np.flatnonzero(allowed & (fw["gc"] == q_gc))
        if len(idx):
            return _pick(idx, "exact")
        idx = np.flatnonzero(allowed & (np.abs(fw["gc"].astype(np.int16) - q_gc) == 1))
        return _pick(idx, "relaxed") if len(idx) else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    if strategy == "complexity_exact":
        idx = np.flatnonzero(allowed & (fw["max_run"] == q_run))
        return _pick(idx, "exact") if len(idx) else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    if strategy == "complexity_relaxed":
        idx = np.flatnonzero(allowed & (fw["max_run"] == q_run))
        if len(idx):
            return _pick(idx, "exact")
        idx = np.flatnonzero(allowed & (np.abs(fw["max_run"].astype(np.int16) - q_run) == 1))
        return _pick(idx, "relaxed") if len(idx) else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    if strategy == "shannon_matched":
        idx = np.flatnonzero(allowed & (np.abs(fw["entropy"] - q_ent) <= shannon_tol))
        return _pick(idx, "exact") if len(idx) else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    if strategy == "joint_gc_complexity_exact":
        idx = np.flatnonzero(allowed & (fw["gc"] == q_gc) & (fw["max_run"] == q_run))
        return _pick(idx, "exact") if len(idx) else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    if strategy == "joint_gc_complexity_relaxed":
        idx = np.flatnonzero(allowed & (fw["gc"] == q_gc) & (fw["max_run"] == q_run))
        if len(idx):
            return _pick(idx, "exact")
        idx = np.flatnonzero(
            allowed
            & (np.abs(fw["gc"].astype(np.int16) - q_gc) <= 1)
            & (np.abs(fw["max_run"].astype(np.int16) - q_run) <= 1)
        )
        return _pick(idx, "relaxed") if len(idx) else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    if strategy == "mononucleotide_exact":
        idx = np.flatnonzero(
            allowed
            & (fw["code"] != q_code)
            & (fw["c_a"] == q_props["count_A"])
            & (fw["c_c"] == q_props["count_C"])
            & (fw["c_g"] == q_props["count_G"])
            & (fw["c_t"] == q_props["count_T"])
        )
        return _pick(idx, "exact") if len(idx) else ControlMatchResult(strategy, None, "unavailable", n_total, 0)

    raise ValueError(f"Unknown control strategy: {strategy}")


def build_occurrence_and_eligibility_tables(
    sequences: np.ndarray,
    labels: np.ndarray,
    fragment_ids: Sequence[str],
    motifs_by_model: Dict[str, List[str]],
    control_strategies: Sequence[str] = DEFAULT_CONTROL_STRATEGIES,
    seed: int = 42,
    k: int = 7,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[Tuple[str, str], Dict[str, Any]]]:
    """Scan unique motifs once across all fragments and audit control availability before inference."""
    all_unique_motifs = sorted({m for ms in motifs_by_model.values() for m in ms})
    seq_tensor = torch.from_numpy(np.asarray(sequences, dtype=np.int64))
    occ_map = scan_motif_occurrences(seq_tensor, all_unique_motifs)

    need_shannon = "shannon_matched" in control_strategies
    motif_props_cache = {m: sequence_properties(m) for m in all_unique_motifs}
    motif_code_cache = {m: _motif_to_base4_code(m) for m in all_unique_motifs}
    frag_windows_cache: Dict[int, Dict[str, np.ndarray]] = {}

    occurrence_rows: List[Dict[str, Any]] = []
    eligibility_rows: List[Dict[str, Any]] = []
    pair_plans: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for motif in all_unique_motifs:
        hits_per_seq = occ_map.get(motif, [])
        q_props = motif_props_cache[motif]
        q_code = motif_code_cache[motif]
        for seq_idx, starts in enumerate(hits_per_seq):
            if not starts:
                continue
            fid = str(fragment_ids[seq_idx])
            sp = int(labels[seq_idx])

            # Precompute fragment window properties once per fragment (cached across motifs)
            fw = frag_windows_cache.get(seq_idx)
            if fw is None:
                fw = _precompute_fragment_windows(np.asarray(sequences[seq_idx], dtype=np.int64), k=k, need_shannon=need_shannon)
                frag_windows_cache[seq_idx] = fw

            occ_rng = np.random.default_rng(deterministic_seed_from_key("occ_pick", seed, fid, motif))
            chosen_motif_start = int(starts[int(occ_rng.integers(0, len(starts)))])

            n_w = int(fw["n_w"])
            allowed = fw["valid"].copy()
            for st in starts:
                lo = max(0, int(st) - k + 1)
                hi = min(n_w, int(st) + k)
                allowed[lo:hi] = False
            n_total = int(np.count_nonzero(allowed))

            ctrl_matches: Dict[str, ControlMatchResult] = {}
            for strat in control_strategies:
                c_rng = np.random.default_rng(deterministic_seed_from_key("ctrl_pick", seed, fid, motif, strat))
                res = _match_control_vectorized(q_props, q_code, fw, allowed, n_total, strat, c_rng)
                ctrl_matches[strat] = res
                eligibility_rows.append({
                    "fragment_id": fid,
                    "fragment_index": int(seq_idx),
                    "species_label": sp,
                    "motif": motif,
                    "control_strategy": strat,
                    "n_motif_occurrences": int(len(starts)),
                    "chosen_motif_start": chosen_motif_start,
                    "control_start": res.start,
                    "match_quality": res.match_quality,
                    "is_eligible": res.start is not None,
                    "n_candidates_total": int(res.n_candidates_total),
                    "n_eligible_windows": int(res.n_eligible_for_strategy),
                    "gc_diff": int(res.gc_diff),
                    "complexity_diff": int(res.complexity_diff),
                })

            occurrence_rows.append({
                "fragment_id": fid,
                "fragment_index": int(seq_idx),
                "species_label": sp,
                "motif": motif,
                "n_occurrences": int(len(starts)),
                "chosen_motif_start": chosen_motif_start,
                "n_canonical_control_candidates": n_total,
                "n_uniform_eligible": int(ctrl_matches["uniform_random"].n_eligible_for_strategy)
                if "uniform_random" in ctrl_matches else n_total,
            })

            pair_plans[(fid, motif)] = {
                "fragment_index": int(seq_idx),
                "species_label": sp,
                "chosen_motif_start": chosen_motif_start,
                "controls": {s: (r.start, r.match_quality) for s, r in ctrl_matches.items()},
            }

    occ_df = pd.DataFrame(occurrence_rows)
    elig_df = pd.DataFrame(eligibility_rows)

    # Summarize per (model, motif, control_strategy)
    summary_rows: List[Dict[str, Any]] = []
    for model_name, motifs in motifs_by_model.items():
        for motif in motifs:
            m_elig = elig_df[elig_df["motif"] == motif] if not elig_df.empty else pd.DataFrame()
            for strat in control_strategies:
                sub = m_elig[m_elig["control_strategy"] == strat] if not m_elig.empty else pd.DataFrame()
                n_containing = int(len(sub))
                n_exact = int((sub["match_quality"] == "exact").sum()) if n_containing else 0
                n_relaxed = int((sub["match_quality"] == "relaxed").sum()) if n_containing else 0
                n_unavail = int((sub["match_quality"] == "unavailable").sum()) if n_containing else 0
                n_eligible = n_exact + n_relaxed
                n_species = int(sub.loc[sub["is_eligible"], "species_label"].nunique()) if n_eligible else 0
                summary_rows.append({
                    "model_name": model_name,
                    "motif": motif,
                    "control_strategy": strat,
                    "motif_containing_fragments": n_containing,
                    "eligible_fragments": n_eligible,
                    "exact_matches": n_exact,
                    "relaxed_matches": n_relaxed,
                    "unavailable": n_unavail,
                    "eligibility_rate": float(n_eligible / n_containing) if n_containing else 0.0,
                    "exact_match_rate": float(n_exact / n_containing) if n_containing else 0.0,
                    "n_eligible_species": n_species,
                })
    matching_summary_df = pd.DataFrame(summary_rows)
    return occ_df, elig_df, matching_summary_df, pair_plans


# ---------------------------------------------------------------------------
# 6. Batched inference & effect computation (Sections 11, 12, 16)
# ---------------------------------------------------------------------------

def _extract_prediction_metrics(
    logits: torch.Tensor,
    true_labels: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """Compute ground-truth prob, log-prob, margin, top-1 pred, and correctness without storing all logits."""
    logits_f32 = logits.float()
    log_probs = F.log_softmax(logits_f32, dim=-1)
    probs = torch.exp(log_probs)

    row_idx = torch.arange(logits_f32.size(0), device=logits_f32.device)
    p_true = probs[row_idx, true_labels]
    log_p_true = torch.log(torch.clamp(p_true, min=eps))

    # Margin = true_logit - max_other_logit
    true_logits = logits_f32[row_idx, true_labels]
    masked = logits_f32.clone()
    masked[row_idx, true_labels] = -float("inf")
    max_other = masked.max(dim=-1).values
    margin = true_logits - max_other

    pred_class = logits_f32.argmax(dim=-1)
    is_correct = (pred_class == true_labels).to(torch.int8)

    return {
        "p_true": p_true.cpu().numpy().astype(np.float64),
        "log_p_true": log_p_true.cpu().numpy().astype(np.float64),
        "margin": margin.cpu().numpy().astype(np.float64),
        "pred_class": pred_class.cpu().numpy().astype(np.int64),
        "is_correct": is_correct.cpu().numpy().astype(np.int8),
    }


def _run_batched_inference(
    model: nn.Module,
    seq_list: List[torch.Tensor],
    label_list: List[int],
    batch_size: int,
    device: torch.device,
    use_amp: bool = False,
) -> Dict[str, np.ndarray]:
    """Run batched forward passes in eval() + inference_mode() returning compact metric arrays."""
    if not seq_list:
        return {
            "p_true": np.array([], dtype=np.float64),
            "log_p_true": np.array([], dtype=np.float64),
            "margin": np.array([], dtype=np.float64),
            "pred_class": np.array([], dtype=np.int64),
            "is_correct": np.array([], dtype=np.int8),
        }

    model.eval()
    buckets: Dict[str, List[np.ndarray]] = {
        "p_true": [], "log_p_true": [], "margin": [], "pred_class": [], "is_correct": [],
    }
    n = len(seq_list)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = torch.stack(seq_list[start:end], dim=0).to(device=device, dtype=torch.long)
            yb = torch.tensor(label_list[start:end], device=device, dtype=torch.long)
            if use_amp and device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    logits = model(xb)
            else:
                logits = model(xb)
            m = _extract_prediction_metrics(logits, yb)
            for key in buckets:
                buckets[key].append(m[key])

    return {key: np.concatenate(vals, axis=0) for key, vals in buckets.items()}


def evaluate_model_composition_controls(
    model_name: str,
    model: nn.Module,
    sequences: np.ndarray,
    labels: np.ndarray,
    fragment_ids: Sequence[str],
    motifs: Sequence[str],
    pair_plans: Dict[Tuple[str, str], Dict[str, Any]],
    control_strategies: Sequence[str] = DEFAULT_CONTROL_STRATEGIES,
    n_repeats: int = 5,
    seed: int = 42,
    batch_size: int = 256,
    device: torch.device = torch.device("cpu"),
    use_amp: bool = False,
    k: int = 7,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluate all candidate motifs for one model with baseline caching & shared pattern perturbations."""
    t_start = time.perf_counter()
    model.eval()
    model.to(device)

    # Identify all fragments that have >= 1 motif occurrence with >= 1 eligible control
    active_frag_indices: set[int] = set()
    active_pairs: List[Tuple[str, str]] = []
    for motif in motifs:
        for seq_idx, fid in enumerate(fragment_ids):
            plan = pair_plans.get((str(fid), motif))
            if plan is None:
                continue
            if any(plan["controls"].get(s, (None, "unavailable"))[0] is not None for s in control_strategies):
                active_frag_indices.add(seq_idx)
                active_pairs.append((str(fid), motif))

    if not active_pairs:
        return pd.DataFrame(), {
            "model_name": model_name,
            "n_active_fragments": 0,
            "n_active_pairs": 0,
            "n_inferences": 0,
            "elapsed_sec": round(time.perf_counter() - t_start, 3),
        }

    # 1. Cache baseline predictions once per active fragment
    sorted_active_frags = sorted(active_frag_indices)
    base_seqs = [torch.from_numpy(np.asarray(sequences[i], dtype=np.int64)) for i in sorted_active_frags]
    base_labels = [int(labels[i]) for i in sorted_active_frags]
    base_metrics = _run_batched_inference(model, base_seqs, base_labels, batch_size, device, use_amp)
    baseline_cache: Dict[int, Dict[str, Any]] = {}
    for pos, seq_idx in enumerate(sorted_active_frags):
        baseline_cache[seq_idx] = {
            "p_true": float(base_metrics["p_true"][pos]),
            "log_p_true": float(base_metrics["log_p_true"][pos]),
            "margin": float(base_metrics["margin"][pos]),
            "pred_class": int(base_metrics["pred_class"][pos]),
            "is_correct": int(base_metrics["is_correct"][pos]),
        }

    # 2. Build shared pattern perturbations & strategy-specific control perturbations
    # Each (fid, motif, r) shares ONE pattern perturbation across all eligible controls!
    pattern_seqs: List[torch.Tensor] = []
    pattern_labels: List[int] = []
    pattern_meta: List[Dict[str, Any]] = []
    pattern_lookup: Dict[Tuple[str, str, int], int] = {}

    ctrl_seqs: List[torch.Tensor] = []
    ctrl_labels: List[int] = []
    ctrl_meta: List[Dict[str, Any]] = []

    for fid, motif in active_pairs:
        plan = pair_plans[(fid, motif)]
        seq_idx = plan["fragment_index"]
        sp = plan["species_label"]
        m_start = plan["chosen_motif_start"]
        orig_seq = torch.from_numpy(np.asarray(sequences[seq_idx], dtype=np.int64))
        orig_motif_str = _tokens_to_str(orig_seq[m_start : m_start + k].tolist())
        orig_motif_props = sequence_properties(orig_motif_str)

        for r in range(n_repeats):
            offsets, derived_seed, off_hash = derive_mutation_offsets(seed, fid, motif, r, k=k)
            p_seq = perturb_region_with_offsets(orig_seq.unsqueeze(0), start=m_start, offsets=offsets).squeeze(0)
            p_motif_str = _tokens_to_str(p_seq[m_start : m_start + k].tolist())
            p_motif_props = sequence_properties(p_motif_str)

            p_idx = len(pattern_seqs)
            pattern_lookup[(fid, motif, r)] = p_idx
            pattern_seqs.append(p_seq)
            pattern_labels.append(sp)
            pattern_meta.append({
                "orig_gc": orig_motif_props["gc_count"],
                "post_gc": p_motif_props["gc_count"],
                "delta_gc": p_motif_props["gc_count"] - orig_motif_props["gc_count"],
                "orig_run": orig_motif_props["max_homopolymer_run"],
                "post_run": p_motif_props["max_homopolymer_run"],
                "offsets_hash": off_hash,
                "derived_seed": derived_seed,
            })

            for strat in control_strategies:
                c_start, c_qual = plan["controls"].get(strat, (None, "unavailable"))
                if c_start is None:
                    continue
                c_orig_str = _tokens_to_str(orig_seq[c_start : c_start + k].tolist())
                c_orig_props = sequence_properties(c_orig_str)
                c_seq = perturb_region_with_offsets(orig_seq.unsqueeze(0), start=c_start, offsets=offsets).squeeze(0)
                c_post_str = _tokens_to_str(c_seq[c_start : c_start + k].tolist())
                c_post_props = sequence_properties(c_post_str)

                ctrl_seqs.append(c_seq)
                ctrl_labels.append(sp)
                ctrl_meta.append({
                    "fragment_id": fid,
                    "fragment_index": seq_idx,
                    "species_label": sp,
                    "motif": motif,
                    "control_strategy": strat,
                    "match_quality": c_qual,
                    "motif_start": m_start,
                    "control_start": c_start,
                    "repeat_idx": r,
                    "pattern_idx": p_idx,
                    "ctrl_orig_gc": c_orig_props["gc_count"],
                    "ctrl_post_gc": c_post_props["gc_count"],
                    "ctrl_delta_gc": c_post_props["gc_count"] - c_orig_props["gc_count"],
                    "ctrl_orig_run": c_orig_props["max_homopolymer_run"],
                    "ctrl_post_run": c_post_props["max_homopolymer_run"],
                })

    pat_metrics = _run_batched_inference(model, pattern_seqs, pattern_labels, batch_size, device, use_amp)
    ctrl_metrics = _run_batched_inference(model, ctrl_seqs, ctrl_labels, batch_size, device, use_amp)

    # 3. Aggregate across the n_repeats Monte Carlo repetitions per (fragment_id, motif, control_strategy)
    repeat_rows: List[Dict[str, Any]] = []
    for c_i, cm in enumerate(ctrl_meta):
        p_i = cm["pattern_idx"]
        pm = pattern_meta[p_i]
        bm = baseline_cache[cm["fragment_index"]]

        dp_pat = bm["p_true"] - float(pat_metrics["p_true"][p_i])
        dp_ctrl = bm["p_true"] - float(ctrl_metrics["p_true"][c_i])
        dlogp_pat = bm["log_p_true"] - float(pat_metrics["log_p_true"][p_i])
        dlogp_ctrl = bm["log_p_true"] - float(ctrl_metrics["log_p_true"][c_i])
        dmarg_pat = bm["margin"] - float(pat_metrics["margin"][p_i])
        dmarg_ctrl = bm["margin"] - float(ctrl_metrics["margin"][c_i])
        dtop1_pat = float(bm["is_correct"] - int(pat_metrics["is_correct"][p_i]))
        dtop1_ctrl = float(bm["is_correct"] - int(ctrl_metrics["is_correct"][c_i]))
        pred_chg_pat = float(int(pat_metrics["pred_class"][p_i]) != bm["pred_class"])
        pred_chg_ctrl = float(int(ctrl_metrics["pred_class"][c_i]) != bm["pred_class"])

        repeat_rows.append({
            "model_name": model_name,
            "fragment_id": cm["fragment_id"],
            "species_label": cm["species_label"],
            "motif": cm["motif"],
            "control_strategy": cm["control_strategy"],
            "match_quality": cm["match_quality"],
            "motif_start": cm["motif_start"],
            "control_start": cm["control_start"],
            "baseline_p_true": bm["p_true"],
            "baseline_correct": bm["is_correct"],
            "delta_p_pattern": dp_pat,
            "delta_p_control": dp_ctrl,
            "delta_p_specific": dp_pat - dp_ctrl,
            "delta_logp_specific": dlogp_pat - dlogp_ctrl,
            "delta_margin_specific": dmarg_pat - dmarg_ctrl,
            "delta_top1_specific": dtop1_pat - dtop1_ctrl,
            "pred_changed_pattern": pred_chg_pat,
            "pred_changed_control": pred_chg_ctrl,
            "motif_orig_gc": pm["orig_gc"],
            "motif_delta_gc": pm["delta_gc"],
            "ctrl_orig_gc": cm["ctrl_orig_gc"],
            "ctrl_delta_gc": cm["ctrl_delta_gc"],
            "abs_delta_gc_mismatch": abs(pm["delta_gc"] - cm["ctrl_delta_gc"]),
            "motif_delta_run": pm["post_run"] - pm["orig_run"],
            "ctrl_delta_run": cm["ctrl_post_run"] - cm["ctrl_orig_run"],
            "offsets_hash": pm["offsets_hash"],
        })

    rep_df = pd.DataFrame(repeat_rows)
    agg_df = (
        rep_df.groupby(
            ["model_name", "fragment_id", "species_label", "motif", "control_strategy", "match_quality", "motif_start", "control_start"],
            as_index=False,
        )
        .agg(
            n_repeats=("delta_p_specific", "count"),
            baseline_p_true=("baseline_p_true", "first"),
            baseline_correct=("baseline_correct", "first"),
            delta_p_pattern=("delta_p_pattern", "mean"),
            delta_p_control=("delta_p_control", "mean"),
            delta_p_specific=("delta_p_specific", "mean"),
            delta_logp_specific=("delta_logp_specific", "mean"),
            delta_margin_specific=("delta_margin_specific", "mean"),
            delta_top1_specific=("delta_top1_specific", "mean"),
            pred_changed_pattern=("pred_changed_pattern", "mean"),
            pred_changed_control=("pred_changed_control", "mean"),
            motif_orig_gc=("motif_orig_gc", "first"),
            mean_motif_delta_gc=("motif_delta_gc", "mean"),
            ctrl_orig_gc=("ctrl_orig_gc", "first"),
            mean_ctrl_delta_gc=("ctrl_delta_gc", "mean"),
            mean_abs_delta_gc_mismatch=("abs_delta_gc_mismatch", "mean"),
            mean_motif_delta_run=("motif_delta_run", "mean"),
            mean_ctrl_delta_run=("ctrl_delta_run", "mean"),
            offsets_hashes=("offsets_hash", lambda s: ",".join(s)),
        )
    )

    elapsed = time.perf_counter() - t_start
    total_inferences = len(base_seqs) + len(pattern_seqs) + len(ctrl_seqs)
    profile = {
        "model_name": model_name,
        "n_active_fragments": len(sorted_active_frags),
        "n_active_pairs": len(active_pairs),
        "n_baseline_inferences": len(base_seqs),
        "n_pattern_inferences": len(pattern_seqs),
        "n_control_inferences": len(ctrl_seqs),
        "n_inferences": total_inferences,
        "elapsed_sec": round(elapsed, 3),
        "throughput_inferences_per_sec": round(total_inferences / elapsed, 1) if elapsed > 0 else 0.0,
    }
    return agg_df, profile


# ---------------------------------------------------------------------------
# 7. Statistical validation & paired control comparisons (Sections 10, 13, 15)
# ---------------------------------------------------------------------------

def _bootstrap_ci(
    values: np.ndarray,
    groups: Optional[np.ndarray] = None,
    n_boot: int = 500,
    seed: int = 42,
) -> Tuple[float, float]:
    """95% percentile bootstrap CI (fragment-level or species-grouped cluster bootstrap)."""
    n = len(values)
    if n < 2:
        v = float(values[0]) if n == 1 else float("nan")
        return v, v
    rng = np.random.default_rng(seed)
    if groups is not None:
        uniq = np.unique(groups)
        if len(uniq) >= 5:
            by_g = [values[groups == g] for g in uniq]
            means = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                picks = rng.integers(0, len(by_g), size=len(by_g))
                sample = np.concatenate([by_g[p] for p in picks])
                means[b] = float(np.mean(sample))
            return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(values[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _rank_biserial(diffs: np.ndarray) -> float:
    """Rank-biserial correlation for paired signed differences."""
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return 0.0
    ranks = pd.Series(np.abs(nz)).rank(method="average").to_numpy()
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    denom = w_pos + w_neg
    return float((w_pos - w_neg) / denom) if denom > 0 else 0.0


def _assign_descriptive_status(
    control_strategy: str,
    n_evaluated: int,
    n_eligible: int,
    p_adj: float,
    mean_specific: float,
    min_support: int = 5,
    alpha: float = 0.05,
    uniform_supported: Optional[bool] = None,
) -> str:
    if n_eligible == 0:
        return "control_unavailable"
    if n_evaluated < min_support:
        return "insufficient_support"
    is_sig = (not np.isnan(p_adj)) and (p_adj < alpha) and (mean_specific > 0.0)
    if is_sig:
        if control_strategy == "uniform_random":
            return "supported_under_uniform_control"
        if control_strategy.startswith("gc_"):
            return "supported_under_gc_control"
        if control_strategy.startswith("complexity_") or control_strategy == "shannon_matched":
            return "supported_under_complexity_control"
        if control_strategy.startswith("joint_"):
            return "supported_under_joint_control"
        return "supported_under_control"
    if control_strategy.startswith("gc_") and uniform_supported is True:
        return "significance_not_retained_under_gc_control"
    return "not_supported_under_control"


def run_statistical_validation(
    effects_df: pd.DataFrame,
    matching_summary_df: pd.DataFrame,
    min_support: int = 5,
    alpha: float = 0.05,
    n_boot: int = 500,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute primary validation, paired common-population comparisons, and support sensitivity."""
    if effects_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # 1. Strategy-specific evaluation (all eligible fragments per strategy)
    stat_rows: List[Dict[str, Any]] = []
    for (model_name, strat), grp in effects_df.groupby(["model_name", "control_strategy"], sort=True):
        raw_rows: List[Dict[str, Any]] = []
        for motif, m_df in grp.groupby("motif", sort=True):
            diffs = m_df["delta_p_specific"].to_numpy(dtype=np.float64)
            pat_eff = m_df["delta_p_pattern"].to_numpy(dtype=np.float64)
            ctrl_eff = m_df["delta_p_control"].to_numpy(dtype=np.float64)
            species = m_df["species_label"].to_numpy()
            n_eval = len(diffs)
            n_exact = int((m_df["match_quality"] == "exact").sum())

            ms_match = matching_summary_df[
                (matching_summary_df["model_name"] == model_name)
                & (matching_summary_df["motif"] == motif)
                & (matching_summary_df["control_strategy"] == strat)
            ]
            n_elig = int(ms_match["eligible_fragments"].iloc[0]) if not ms_match.empty else n_eval
            exact_rate = float(n_exact / n_eval) if n_eval > 0 else 0.0

            if n_eval >= min_support:
                _, p_raw = compute_wilcoxon_signed_rank(pat_eff, ctrl_eff, alternative="greater")
            else:
                p_raw = float("nan")

            ci_lo, ci_hi = _bootstrap_ci(diffs, groups=None, n_boot=n_boot, seed=seed)
            sp_ci_lo, sp_ci_hi = _bootstrap_ci(diffs, groups=species, n_boot=n_boot, seed=seed)

            raw_rows.append({
                "model_name": model_name,
                "motif": motif,
                "control_strategy": strat,
                "population": "strategy_specific",
                "n_eligible": n_elig,
                "n_evaluated": n_eval,
                "n_species": int(len(np.unique(species))),
                "exact_match_rate": exact_rate,
                "mean_pattern_effect": float(np.mean(pat_eff)),
                "mean_control_effect": float(np.mean(ctrl_eff)),
                "mean_specific_effect": float(np.mean(diffs)),
                "median_specific_effect": float(np.median(diffs)),
                "std_specific_effect": float(np.std(diffs, ddof=1)) if n_eval > 1 else 0.0,
                "iqr_specific_effect": float(np.percentile(diffs, 75) - np.percentile(diffs, 25)),
                "prop_positive": float(np.mean(diffs > 0)),
                "rank_biserial": _rank_biserial(diffs),
                "ci_lower": ci_lo,
                "ci_upper": ci_hi,
                "species_cluster_ci_lower": sp_ci_lo,
                "species_cluster_ci_upper": sp_ci_hi,
                "raw_p_value": float(p_raw),
                "mean_delta_logp_specific": float(m_df["delta_logp_specific"].mean()),
                "mean_delta_margin_specific": float(m_df["delta_margin_specific"].mean()),
                "mean_delta_top1_specific": float(m_df["delta_top1_specific"].mean()),
                "mean_abs_delta_gc_mismatch": float(m_df["mean_abs_delta_gc_mismatch"].mean()),
            })

        # Apply BH-FDR across all tested motifs (n_evaluated >= min_support) in this (model, strategy) family
        tested_idx = [i for i, r in enumerate(raw_rows) if not np.isnan(r["raw_p_value"])]
        if tested_idx:
            p_arr = np.array([raw_rows[i]["raw_p_value"] for i in tested_idx], dtype=np.float64)
            _, p_adj = multipletests_fdr_bh(p_arr, alpha=alpha)
            for pos, orig_i in enumerate(tested_idx):
                raw_rows[orig_i]["adjusted_p_value"] = float(p_adj[pos])
        for r in raw_rows:
            if "adjusted_p_value" not in r:
                r["adjusted_p_value"] = float("nan")
        stat_rows.extend(raw_rows)

    stat_df = pd.DataFrame(stat_rows)

    # Track uniform_random support per (model, motif) for descriptive status assignment
    uniform_sig: Dict[Tuple[str, str], bool] = {}
    if not stat_df.empty:
        u_sub = stat_df[stat_df["control_strategy"] == "uniform_random"]
        for _, r in u_sub.iterrows():
            uniform_sig[(str(r["model_name"]), str(r["motif"]))] = bool(
                (r["n_evaluated"] >= min_support)
                and (not np.isnan(r["adjusted_p_value"]))
                and (r["adjusted_p_value"] < alpha)
                and (r["mean_specific_effect"] > 0.0)
            )

        stat_df["status"] = [
            _assign_descriptive_status(
                control_strategy=str(r["control_strategy"]),
                n_evaluated=int(r["n_evaluated"]),
                n_eligible=int(r["n_eligible"]),
                p_adj=float(r["adjusted_p_value"]),
                mean_specific=float(r["mean_specific_effect"]),
                min_support=min_support,
                alpha=alpha,
                uniform_supported=uniform_sig.get((str(r["model_name"]), str(r["motif"]))),
            )
            for _, r in stat_df.iterrows()
        ]

    # 2. Direct paired control comparisons on COMMON eligible population (Section 10.2 & 13.3)
    comparison_pairs = [
        ("uniform_random", "gc_exact"),
        ("uniform_random", "complexity_exact"),
        ("uniform_random", "joint_gc_complexity_exact"),
        ("uniform_random", "mononucleotide_exact"),
    ]
    paired_rows: List[Dict[str, Any]] = []
    for base_ctrl, comp_ctrl in comparison_pairs:
        base_df = effects_df[effects_df["control_strategy"] == base_ctrl]
        comp_df = effects_df[effects_df["control_strategy"] == comp_ctrl]
        if base_df.empty or comp_df.empty:
            continue
        merged = base_df.merge(
            comp_df,
            on=["model_name", "fragment_id", "species_label", "motif", "motif_start"],
            suffixes=("_base", "_comp"),
            how="inner",
        )
        if merged.empty:
            continue
        for model_name, m_grp in merged.groupby("model_name", sort=True):
            fam_rows: List[Dict[str, Any]] = []
            for motif, grp in m_grp.groupby("motif", sort=True):
                eff_base = grp["delta_p_specific_base"].to_numpy(dtype=np.float64)
                eff_comp = grp["delta_p_specific_comp"].to_numpy(dtype=np.float64)
                delta_ctrl = eff_base - eff_comp
                n_common = len(delta_ctrl)
                if n_common >= min_support:
                    _, p_diff = compute_wilcoxon_signed_rank(eff_base, eff_comp, alternative="two-sided")
                    _, p_base_c = compute_wilcoxon_signed_rank(
                        grp["delta_p_pattern_base"].to_numpy(), grp["delta_p_control_base"].to_numpy(), alternative="greater"
                    )
                    _, p_comp_c = compute_wilcoxon_signed_rank(
                        grp["delta_p_pattern_comp"].to_numpy(), grp["delta_p_control_comp"].to_numpy(), alternative="greater"
                    )
                else:
                    p_diff = p_base_c = p_comp_c = float("nan")
                ci_lo, ci_hi = _bootstrap_ci(delta_ctrl, n_boot=n_boot, seed=seed)
                pop_hash = hashlib.sha256(
                    ",".join(sorted(grp["fragment_id"].astype(str).tolist())).encode("utf-8")
                ).hexdigest()[:16]
                fam_rows.append({
                    "model_name": model_name,
                    "motif": motif,
                    "comparison": f"{base_ctrl}_vs_{comp_ctrl}",
                    "base_control": base_ctrl,
                    "compared_control": comp_ctrl,
                    "common_population_n": n_common,
                    "common_population_sha256_16": pop_hash,
                    "mean_specific_base_common": float(np.mean(eff_base)),
                    "mean_specific_compared_common": float(np.mean(eff_comp)),
                    "mean_delta_control_effect": float(np.mean(delta_ctrl)),
                    "ci_lower_delta_control": ci_lo,
                    "ci_upper_delta_control": ci_hi,
                    "raw_p_base_common": float(p_base_c),
                    "raw_p_compared_common": float(p_comp_c),
                    "raw_p_control_diff": float(p_diff),
                })
            tested = [i for i, r in enumerate(fam_rows) if not np.isnan(r["raw_p_control_diff"])]
            if tested:
                _, padj = multipletests_fdr_bh(
                    np.array([fam_rows[i]["raw_p_control_diff"] for i in tested], dtype=np.float64), alpha=alpha
                )
                for pos, idx in enumerate(tested):
                    fam_rows[idx]["adjusted_p_control_diff"] = float(padj[pos])
            for r in fam_rows:
                if "adjusted_p_control_diff" not in r:
                    r["adjusted_p_control_diff"] = float("nan")
            paired_rows.extend(fam_rows)

    paired_df = pd.DataFrame(paired_rows)

    # 3. Support-threshold sensitivity (N >= 5, 20, 50, 100) + baseline correctness stratification
    sens_rows: List[Dict[str, Any]] = []
    for threshold in (5, 20, 50, 100):
        for (model_name, strat), grp in stat_df.groupby(["model_name", "control_strategy"], sort=True):
            sub = grp[grp["n_evaluated"] >= threshold]
            n_tested = int(len(sub))
            n_sig = int(((sub["adjusted_p_value"] < alpha) & (sub["mean_specific_effect"] > 0)).sum()) if n_tested else 0
            sens_rows.append({
                "model_name": model_name,
                "control_strategy": strat,
                "stratum": f"min_support_{threshold}",
                "n_motifs_tested": n_tested,
                "n_motifs_significant": n_sig,
                "mean_specific_effect_across_motifs": float(sub["mean_specific_effect"].mean()) if n_tested else float("nan"),
            })
    for corr_val, label in ((1, "initially_correct"), (0, "initially_incorrect")):
        sub_eff = effects_df[effects_df["baseline_correct"] == corr_val]
        if sub_eff.empty:
            continue
        for (model_name, strat), grp in sub_eff.groupby(["model_name", "control_strategy"], sort=True):
            sens_rows.append({
                "model_name": model_name,
                "control_strategy": strat,
                "stratum": label,
                "n_motifs_tested": int(grp["motif"].nunique()),
                "n_motifs_significant": -1,
                "mean_specific_effect_across_motifs": float(grp["delta_p_specific"].mean()),
            })
    sensitivity_df = pd.DataFrame(sens_rows)

    return stat_df, paired_df, sensitivity_df


# ---------------------------------------------------------------------------
# 8. End-to-end orchestrator with checkpointing, resume & 13 artifacts
# ---------------------------------------------------------------------------

def run_composition_controlled_experiment(
    models_dict: Dict[str, nn.Module],
    sequences: np.ndarray,
    labels: np.ndarray,
    fragment_ids: Sequence[str],
    output_dir: Path,
    run_id: str,
    run_profile: str = "pilot",
    is_smoke_test: bool = False,
    control_strategies: Sequence[str] = DEFAULT_CONTROL_STRATEGIES,
    n_repeats: int = 5,
    seed: int = 42,
    batch_size: int = 256,
    device: torch.device = torch.device("cpu"),
    use_amp: bool = False,
    checkpoint_paths: Optional[Dict[str, str]] = None,
    dataset_ref: str = "unknown",
    resume_run: bool = True,
    n_boot: int = 500,
) -> Dict[str, Any]:
    """Execute the full composition-controlled motif perturbation pipeline and emit all 13 artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tracemalloc.start()
    t_total_start = time.perf_counter()

    # 1. Motif inventory
    inventory_df = build_motif_inventory(models_dict)
    motifs_by_model = unique_motifs_by_model(inventory_df)
    inventory_path = out_dir / "motif_inventory.csv"
    inventory_df.to_csv(inventory_path, index=False)

    # 2. Sample selection record
    max_frags = PROFILE_FRAGMENT_COUNTS.get(run_profile, len(fragment_ids))
    sel_idx = sample_fragments_stratified(fragment_ids, labels, max_fragments=max_frags, seed=seed)
    sel_seqs = np.asarray(sequences[sel_idx], dtype=np.int64)
    sel_labels = np.asarray(labels[sel_idx], dtype=np.int64)
    sel_fids = [str(fragment_ids[i]) for i in sel_idx]

    sample_df = pd.DataFrame({
        "fragment_id": sel_fids,
        "original_index": sel_idx.astype(np.int64),
        "species_label": sel_labels,
    })
    sample_path = out_dir / "sample_selection.parquet"
    sample_df.to_parquet(sample_path, index=False)

    # 3. Occurrence index & mandatory control availability audit
    t_scan = time.perf_counter()
    occ_df, elig_df, matching_summary_df, pair_plans = build_occurrence_and_eligibility_tables(
        sel_seqs, sel_labels, sel_fids, motifs_by_model, control_strategies=control_strategies, seed=seed,
    )
    scan_sec = round(time.perf_counter() - t_scan, 3)

    occ_path = out_dir / "motif_occurrence_summary.parquet"
    elig_path = out_dir / "control_eligibility.parquet"
    match_summary_path = out_dir / "control_matching_summary.csv"
    occ_df.to_parquet(occ_path, index=False)
    elig_df.to_parquet(elig_path, index=False)
    matching_summary_df.to_csv(match_summary_path, index=False)

    # 4. Per-model perturbation evaluation with checkpointing & resume
    per_model_dfs: List[pd.DataFrame] = []
    model_profiles: List[Dict[str, Any]] = []
    completed_models: List[str] = []

    for model_name, model in models_dict.items():
        model_ckpt_parquet = ckpt_dir / f"effects_{model_name}.parquet"
        model_ckpt_profile = ckpt_dir / f"profile_{model_name}.json"

        if resume_run and model_ckpt_parquet.is_file() and model_ckpt_profile.is_file():
            m_df = pd.read_parquet(model_ckpt_parquet)
            m_prof = json.loads(model_ckpt_profile.read_text(encoding="utf-8"))
            m_prof["resumed"] = True
        else:
            m_df, m_prof = evaluate_model_composition_controls(
                model_name=model_name,
                model=model,
                sequences=sel_seqs,
                labels=sel_labels,
                fragment_ids=sel_fids,
                motifs=motifs_by_model[model_name],
                pair_plans=pair_plans,
                control_strategies=control_strategies,
                n_repeats=n_repeats,
                seed=seed,
                batch_size=batch_size,
                device=device,
                use_amp=use_amp,
            )
            m_prof["resumed"] = False
            m_df.to_parquet(model_ckpt_parquet, index=False)
            model_ckpt_profile.write_text(json.dumps(m_prof, indent=2), encoding="utf-8")

        per_model_dfs.append(m_df)
        model_profiles.append(m_prof)
        completed_models.append(model_name)

    effects_df = pd.concat(per_model_dfs, ignore_index=True) if per_model_dfs else pd.DataFrame()
    effects_path = out_dir / "sequence_motif_effects.parquet"
    effects_df.to_parquet(effects_path, index=False)

    # 5. Statistical validation, paired comparisons, and support sensitivity
    stat_df, paired_df, sensitivity_df = run_statistical_validation(
        effects_df, matching_summary_df, min_support=5, alpha=0.05, n_boot=n_boot, seed=seed
    )
    stat_path = out_dir / "statistical_validation.csv"
    summary_path = out_dir / "motif_perturbation_summary.csv"
    paired_path = out_dir / "paired_control_comparison.csv"
    sens_path = out_dir / "sampling_sensitivity.csv"

    stat_df.to_csv(stat_path, index=False)
    # Consolidated primary table with required columns
    primary_cols = [
        c for c in [
            "model_name", "motif", "control_strategy", "population",
            "n_eligible", "n_evaluated", "exact_match_rate",
            "mean_pattern_effect", "mean_control_effect", "mean_specific_effect",
            "ci_lower", "ci_upper", "raw_p_value", "adjusted_p_value", "status",
        ] if c in stat_df.columns
    ]
    stat_df[primary_cols].to_csv(summary_path, index=False) if not stat_df.empty else pd.DataFrame(columns=primary_cols).to_csv(summary_path, index=False)
    paired_df.to_csv(paired_path, index=False)
    sensitivity_df.to_csv(sens_path, index=False)

    # 6. Computational profile
    _, peak_ram_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if device.type == "cuda" and torch.cuda.is_available()
        else 0.0
    )
    total_elapsed = round(time.perf_counter() - t_total_start, 3)
    comp_profile = {
        "run_id": run_id,
        "run_profile": run_profile,
        "is_smoke_test": bool(is_smoke_test),
        "device": str(device),
        "precision": "amp_fp16" if (use_amp and device.type == "cuda") else "fp32",
        "n_fragments": int(len(sel_fids)),
        "n_species_represented": int(len(np.unique(sel_labels))),
        "occurrence_scan_sec": scan_sec,
        "total_elapsed_sec": total_elapsed,
        "peak_traced_ram_mb": round(peak_ram_bytes / (1024 * 1024), 2),
        "peak_allocated_vram_mb": peak_vram_mb,
        "models": model_profiles,
    }
    comp_path = out_dir / "computational_profile.json"
    comp_path.write_text(json.dumps(comp_profile, indent=2), encoding="utf-8")

    # 7. Execution report
    status_counts = (
        stat_df.groupby(["control_strategy", "status"]).size().to_dict()
        if not stat_df.empty else {}
    )
    report_lines = [
        f"# Composition-Controlled Motif Perturbation Report (`{run_id}`)",
        "",
        f"- **Protocol:** `{PROTOCOL_ID}`",
        f"- **Profile:** `{run_profile}` | **Smoke Test:** `{is_smoke_test}`",
        f"- **Fragments evaluated:** `{len(sel_fids)}` (`{len(np.unique(sel_labels))}` species)",
        f"- **Models completed:** `{', '.join(completed_models)}`",
        f"- **Controls:** `{', '.join(control_strategies)}`",
        f"- **Total runtime:** `{total_elapsed}s` | **Scan:** `{scan_sec}s` | **Peak VRAM:** `{peak_vram_mb} MB`",
        "",
        "## Status summary by control strategy",
        "",
        "```json",
        json.dumps({f"{k[0]}::{k[1]}": int(v) for k, v in status_counts.items()}, indent=2),
        "```",
    ]
    report_path = out_dir / "execution_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    # 8. Final manifest (strict completeness gate)
    all_models_done = set(completed_models) == set(models_dict.keys())
    run_status = "complete" if all_models_done else "partial"
    ckpt_identities = {
        k: file_identity(v) for k, v in (checkpoint_paths or {}).items()
    }
    artifact_hashes = {
        name: file_identity(out_dir / name)
        for name in REQUIRED_ARTIFACTS
        if name != "manifest.json" and (out_dir / name).is_file()
    }
    manifest = {
        "protocol": PROTOCOL_ID,
        "run_id": run_id,
        "run_profile": run_profile,
        "status": run_status,
        "is_smoke_test": bool(is_smoke_test),
        "publication_eligible": (not bool(is_smoke_test)) and (run_status == "complete"),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "seed": int(seed),
        "n_repeats": int(n_repeats),
        "batch_size": int(batch_size),
        "device": str(device),
        "precision": comp_profile["precision"],
        "hardware": platform.processor() or platform.machine(),
        "library_versions": get_library_versions(),
        "dataset_ref": dataset_ref,
        "n_fragments": int(len(sel_fids)),
        "n_unique_model_motif_pairs": int(sum(len(v) for v in motifs_by_model.values())),
        "control_strategies": list(control_strategies),
        "checkpoints": ckpt_identities,
        "artifacts": artifact_hashes,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest
