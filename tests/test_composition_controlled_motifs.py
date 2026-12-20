"""Automated verification of all 20 contracts for Composition-Controlled Motif Perturbation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from viral_cnn.interpretability.composition_controls import (
    DEFAULT_CONTROL_STRATEGIES,
    REQUIRED_ARTIFACTS,
    build_motif_inventory,
    build_occurrence_and_eligibility_tables,
    derive_mutation_offsets,
    enumerate_non_overlapping_canonical_windows,
    evaluate_model_composition_controls,
    match_control_for_strategy,
    run_composition_controlled_experiment,
    run_statistical_validation,
    sample_fragments_stratified,
    sequence_properties,
    unique_motifs_by_model,
)
from viral_cnn.interpretability.composition_figures import generate_all_composition_figures
from viral_cnn.interpretability.motifs import (
    multipletests_fdr_bh,
    perturb_region_with_offsets,
    scan_motif_occurrences,
)


class _TinyConv1DClassifier(nn.Module):
    """Minimal deterministic 1D CNN with conv1(4, 64, 7) for fast unit testing."""

    def __init__(self, num_classes: int = 4, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.conv1 = nn.Conv1d(4, 64, kernel_size=7, stride=1, padding=3)
        with torch.no_grad():
            self.conv1.weight.copy_(torch.randn(self.conv1.weight.shape, generator=g))
            # Force filter 0 and 1 to identical consensus GGGGGGG to test deduplication
            self.conv1.weight[0].fill_(-1.0)
            self.conv1.weight[0, 2, :] = 2.0  # G
            self.conv1.weight[1].fill_(-1.0)
            self.conv1.weight[1, 2, :] = 2.0  # G
            # Force filter 2 to ACGTACG
            self.conv1.weight[2].fill_(-1.0)
            for pos, ch in enumerate([0, 1, 2, 3, 0, 1, 2]):
                self.conv1.weight[2, ch, pos] = 2.0
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        valid = (x >= 0) & (x < 4)
        oh = torch.zeros((x.size(0), 4, x.size(1)), device=x.device, dtype=torch.float32)
        safe = torch.where(valid, x, torch.zeros_like(x))
        oh.scatter_(1, safe.unsqueeze(1), valid.unsqueeze(1).float())
        h = torch.relu(self.conv1(oh)).mean(dim=-1)
        return self.fc(h)


def _str_to_tokens(s: str) -> np.ndarray:
    mp = {"A": 0, "C": 1, "G": 2, "T": 3}
    return np.array([mp.get(c, 4) for c in s], dtype=np.int64)


# 1 & 2. Deterministic extraction and duplicate consensus removal
def test_01_02_deterministic_motif_extraction_and_deduplication():
    m1 = _TinyConv1DClassifier(seed=7)
    m2 = _TinyConv1DClassifier(seed=7)
    inv1 = build_motif_inventory({"m": m1})
    inv2 = build_motif_inventory({"m": m2})
    assert inv1["consensus_motif"].tolist() == inv2["consensus_motif"].tolist()
    assert len(inv1) == 64
    assert inv1.loc[0, "consensus_motif"] == "GGGGGGG"
    assert inv1.loc[1, "consensus_motif"] == "GGGGGGG"
    assert inv1.loc[0, "n_filters_same_consensus"] >= 2
    uniq = unique_motifs_by_model(inv1)["m"]
    assert len(uniq) < 64
    assert len(uniq) == len(set(uniq))


# 3. Overlapping occurrence detection
def test_03_overlapping_occurrence_detection():
    # AAAAAAAAA has 3 overlapping occurrences of AAAAAAA at 0, 1, 2
    seq = torch.tensor([_str_to_tokens("AAAAAAAAA" + "C" * 20)], dtype=torch.long)
    hits = scan_motif_occurrences(seq, ["AAAAAAA"])["AAAAAAA"][0]
    assert hits == [0, 1, 2]


# 4 & 5. Non-overlapping control exclusion and invalid/padding base exclusion
def test_04_05_exclude_overlapping_and_invalid_bases():
    # Motif at 0..6; padding 'N' at 10; only windows starting >= 11 are valid
    seq_str = "ACGTACG" + "TTT" + "N" + "ACGTACGTAC"
    tok = _str_to_tokens(seq_str)
    cands = enumerate_non_overlapping_canonical_windows(tok, motif_starts=[0], k=7)
    starts = [c[0] for c in cands]
    assert all(s >= 11 for s in starts)
    assert all("N" not in c[1] for c in cands)


# 6, 7, 8, 9, 10, 11. Exact GC, Complexity, Joint, Mononucleotide, Unavailable, Homopolymer impossibility
def test_06_to_11_control_matching_contracts():
    motif = "ACGTTCG"  # GC=4, max_run=2 (TT), comp=(1,2,2,2)
    # Build sequence containing:
    # - motif at 0..6
    # - exact mononucleotide & GC & complexity match at 10..16: "GCTTACG" (A=1,C=2,G=2,T=2, GC=4, max_run=2)
    # - GC-only mismatch / complexity mismatch elsewhere
    seq_str = motif + "NNN" + "GCTTACG" + "NNN" + "AAAAAAA"
    tok = _str_to_tokens(seq_str)
    cands = enumerate_non_overlapping_canonical_windows(tok, motif_starts=[0], k=7)
    rng = np.random.default_rng(42)

    r_gc = match_control_for_strategy(motif, cands, "gc_exact", rng)
    assert r_gc.match_quality == "exact" and r_gc.start == 10 and r_gc.gc_diff == 0

    r_cx = match_control_for_strategy(motif, cands, "complexity_exact", rng)
    assert r_cx.match_quality == "exact" and r_cx.start == 10 and r_cx.complexity_diff == 0

    r_joint = match_control_for_strategy(motif, cands, "joint_gc_complexity_exact", rng)
    assert r_joint.match_quality == "exact" and r_joint.start == 10

    r_mono = match_control_for_strategy(motif, cands, "mononucleotide_exact", rng)
    assert r_mono.match_quality == "exact" and r_mono.start == 10

    # Unavailable when no match exists (never silent unmatched fallback!)
    tok_only_at = _str_to_tokens("GGGGGGG" + "NNN" + "ATATATATAT")
    cands_at = enumerate_non_overlapping_canonical_windows(tok_only_at, motif_starts=[0], k=7)
    r_unavail = match_control_for_strategy("GGGGGGG", cands_at, "gc_exact", rng)
    assert r_unavail.match_quality == "unavailable" and r_unavail.start is None

    r_joint_unavail = match_control_for_strategy("GGGGGGG", cands_at, "joint_gc_complexity_exact", rng)
    assert r_joint_unavail.match_quality == "unavailable" and r_joint_unavail.start is None

    # Contract 11: Homopolymer cannot have a DISTINCT window with identical mononucleotide composition
    tok_homo = _str_to_tokens("GGGGGGG" + "NNN" + "GGGGGGG" + "NNN" + "CCCCCCC")
    cands_homo = enumerate_non_overlapping_canonical_windows(tok_homo, motif_starts=[0], k=7)
    r_homo_mono = match_control_for_strategy("GGGGGGG", cands_homo, "mononucleotide_exact", rng)
    assert r_homo_mono.match_quality == "unavailable" and r_homo_mono.start is None


# 12, 13, 14. All 7 bases altered, shared offsets, independent perturbed copies
def test_12_13_14_mandatory_mutation_shared_offsets_and_independent_copies():
    orig = torch.tensor([_str_to_tokens("ACGTACG" + "TTTTTTTTTT" + "GCTTACG")], dtype=torch.long)
    offsets, _, h1 = derive_mutation_offsets(42, "frag_1", "ACGTACG", repeat_idx=0, k=7)
    offsets2, _, h2 = derive_mutation_offsets(42, "frag_1", "ACGTACG", repeat_idx=0, k=7)
    assert h1 == h2 and torch.equal(offsets, offsets2)
    assert torch.all((offsets >= 1) & (offsets <= 3))

    p_copy = perturb_region_with_offsets(orig, start=0, offsets=offsets)
    c_copy = perturb_region_with_offsets(orig, start=17, offsets=offsets)

    # All 7 bases strictly modified in their respective windows
    assert torch.all(p_copy[0, 0:7] != orig[0, 0:7])
    assert torch.all(c_copy[0, 17:24] != orig[0, 17:24])
    # Copies remain independent: untouched outside perturbed window, original untouched
    assert torch.equal(p_copy[0, 7:], orig[0, 7:])
    assert torch.equal(c_copy[0, :17], orig[0, :17])


# 15, 16, 17. Repeat aggregation before testing, BH-FDR, common eligible population
def test_15_16_17_repeat_aggregation_bh_fdr_and_common_population():
    # BH-FDR check
    pvals = np.array([0.001, 0.02, 0.5])
    rej, padj = multipletests_fdr_bh(pvals, alpha=0.05)
    assert padj[0] <= padj[1] <= padj[2]
    assert bool(rej[0]) is True and bool(rej[2]) is False

    # End-to-end tiny model check on 10 fragments
    model = _TinyConv1DClassifier(num_classes=4, seed=1)
    rng = np.random.default_rng(42)
    seqs = rng.integers(0, 4, size=(12, 64), dtype=np.int64)
    for i in range(12):
        seqs[i, 5:12] = _str_to_tokens("ACGTACG")
        if i < 8:  # Only first 8 have exact GC+complexity match
            seqs[i, 30:37] = _str_to_tokens("GCTTACG")
        else:
            seqs[i, 12:] = 0  # All A -> no GC=4 match
    labels = np.array([i % 4 for i in range(12)], dtype=np.int64)
    fids = [f"f_{i:02d}" for i in range(12)]
    motifs_by_model = {"m": ["ACGTACG"]}
    controls = ["uniform_random", "gc_exact"]

    _, _, match_df, plans = build_occurrence_and_eligibility_tables(
        seqs, labels, fids, motifs_by_model, control_strategies=controls, seed=42
    )
    eff_df, _ = evaluate_model_composition_controls(
        "m", model, seqs, labels, fids, ["ACGTACG"], plans, control_strategies=controls, n_repeats=5, seed=42
    )
    # Contract 15: 5 repeats aggregated into 1 row per (fragment, motif, control)
    u_rows = eff_df[eff_df["control_strategy"] == "uniform_random"]
    assert len(u_rows) == 12
    assert (u_rows["n_repeats"] == 5).all()

    # Contract 17: common eligible population for uniform vs gc_exact has exact intersection size 8
    stat_df, paired_df, _ = run_statistical_validation(eff_df, match_df, min_support=5, n_boot=50)
    assert int(paired_df.iloc[0]["common_population_n"]) == 8
    assert int(stat_df[stat_df["control_strategy"] == "uniform_random"].iloc[0]["n_evaluated"]) == 12
    assert int(stat_df[stat_df["control_strategy"] == "gc_exact"].iloc[0]["n_evaluated"]) == 8


# 18. Stratified sampling reproducibility and incremental prefix property
def test_18_stratified_sampling_reproducibility():
    fids = [f"frag_{i:04d}" for i in range(200)]
    labels = [i % 20 for i in range(200)]
    s1 = sample_fragments_stratified(fids, labels, max_fragments=40, seed=42)
    s2 = sample_fragments_stratified(fids, labels, max_fragments=40, seed=42)
    assert np.array_equal(s1, s2)
    s_larger = sample_fragments_stratified(fids, labels, max_fragments=80, seed=42)
    assert set(s1.tolist()).issubset(set(s_larger.tolist()))
    # Balanced across all 20 species (2 per species for N=40)
    assert len(set(labels[i] for i in s1)) == 20


# 19 & 20. Resume reproducibility, all 13 artifacts, figures, and smoke-test publication exclusion
def test_19_20_resume_reproducibility_artifacts_and_smoke_exclusion(tmp_path: Path):
    models = {"m1": _TinyConv1DClassifier(num_classes=4, seed=1), "m2": _TinyConv1DClassifier(num_classes=4, seed=2)}
    rng = np.random.default_rng(42)
    seqs = rng.integers(0, 4, size=(20, 64), dtype=np.int64)
    for i in range(20):
        seqs[i, 5:12] = _str_to_tokens("ACGTACG")
        seqs[i, 30:37] = _str_to_tokens("GCTTACG")
    labels = np.array([i % 4 for i in range(20)], dtype=np.int64)
    fids = [f"f_{i:03d}" for i in range(20)]
    controls = ["uniform_random", "gc_exact", "complexity_exact", "joint_gc_complexity_exact", "mononucleotide_exact"]

    out_dir = tmp_path / "run_smoke"
    m_first = run_composition_controlled_experiment(
        models, seqs, labels, fids, out_dir, run_id="smoke-1", run_profile="smoke",
        is_smoke_test=True, control_strategies=controls, n_repeats=3, seed=42, resume_run=False, n_boot=50,
    )
    # Contract 20: smoke test is NEVER publication eligible
    assert m_first["is_smoke_test"] is True
    assert m_first["publication_eligible"] is False
    for art in REQUIRED_ARTIFACTS:
        assert (out_dir / art).is_file(), f"Missing artifact: {art}"

    eff_first = pd.read_parquet(out_dir / "sequence_motif_effects.parquet")

    # Contract 19: Resume produces identical effects and marks models as resumed
    m_resumed = run_composition_controlled_experiment(
        models, seqs, labels, fids, out_dir, run_id="smoke-1", run_profile="smoke",
        is_smoke_test=True, control_strategies=controls, n_repeats=3, seed=42, resume_run=True, n_boot=50,
    )
    eff_resumed = pd.read_parquet(out_dir / "sequence_motif_effects.parquet")
    pd.testing.assert_frame_equal(eff_first, eff_resumed)
    prof = json.loads((out_dir / "computational_profile.json").read_text(encoding="utf-8"))
    assert all(mp["resumed"] is True for mp in prof["models"])

    # Figures A-E generation check
    figs = generate_all_composition_figures(out_dir)
    assert len(figs) == 5
    for paths in figs.values():
        assert Path(paths["pdf"]).is_file() and Path(paths["png"]).is_file()
