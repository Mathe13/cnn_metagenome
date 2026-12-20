"""Figure generation (Figures A-E) for composition-controlled motif perturbation experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {"pdf": str(pdf_path), "png": str(png_path)}


def generate_all_composition_figures(run_dir: Path) -> Dict[str, Dict[str, str]]:
    """Generate Figures A through E from a completed composition-controlled motif run directory."""
    run_dir = Path(run_dir)
    fig_dir = run_dir / "figures"
    outputs: Dict[str, Dict[str, str]] = {}

    inv_path = run_dir / "motif_inventory.csv"
    match_path = run_dir / "control_matching_summary.csv"
    stat_path = run_dir / "statistical_validation.csv"

    inv_df = pd.read_csv(inv_path) if inv_path.is_file() else pd.DataFrame()
    match_df = pd.read_csv(match_path) if match_path.is_file() else pd.DataFrame()
    stat_df = pd.read_csv(stat_path) if stat_path.is_file() else pd.DataFrame()

    # Figure A — Candidate pattern extraction schematic & unique-motif summary
    fig, ax = plt.subplots(figsize=(7, 3.6))
    if not inv_df.empty:
        summary = inv_df.groupby("model_name").agg(
            total_filters=("filter_index", "count"),
            unique_motifs=("consensus_motif", "nunique"),
        ).reset_index()
        x = np.arange(len(summary))
        ax.bar(x - 0.18, summary["total_filters"], width=0.35, label="Total conv1 filters (64)", color="#9aa0a6")
        ax.bar(x + 0.18, summary["unique_motifs"], width=0.35, label="Unique signed-weight 7-mers", color="#1a73e8")
        ax.set_xticks(x)
        ax.set_xticklabels(summary["model_name"], rotation=20, ha="right")
        ax.set_ylabel("Count")
        ax.set_title("Figure A: First-Layer Consensus 7-mer Extraction & Deduplication")
        ax.legend(frameon=False)
    else:
        ax.text(0.5, 0.5, "No motif inventory available", ha="center", va="center")
    outputs["figure_A_pattern_extraction"] = _save_fig(fig, fig_dir, "figure_A_pattern_extraction")

    # Figure B — Matched perturbation protocol schematic
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.axis("off")
    steps = [
        (0.02, 0.55, "Original 512 bp fragment\n(p_true baseline)"),
        (0.32, 0.72, "Copy 1: Motif 7-mer\n(x + delta) mod 4"),
        (0.32, 0.25, "Copy 2: Matched Control 7-mer\n(same delta, non-overlapping)"),
        (0.68, 0.50, "Delta_p_specific =\nDelta_p_pattern - Delta_p_control\n(avg over 5 repeats)"),
    ]
    for x0, y0, label in steps:
        ax.text(
            x0, y0, label, fontsize=9, va="center",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#f1f3f4", edgecolor="#5f6368"),
        )
    ax.annotate("", xy=(0.31, 0.72), xytext=(0.24, 0.58), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(0.31, 0.25), xytext=(0.24, 0.50), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(0.67, 0.55), xytext=(0.57, 0.72), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(0.67, 0.45), xytext=(0.57, 0.25), arrowprops=dict(arrowstyle="->"))
    ax.set_title("Figure B: Paired Localized Perturbation Protocol (Shared Offsets)")
    outputs["figure_B_perturbation_protocol"] = _save_fig(fig, fig_dir, "figure_B_perturbation_protocol")

    # Figure C — Composition-controlled effects (effect sizes + 95% CIs across primary controls)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    primary = ["uniform_random", "gc_exact", "complexity_exact", "joint_gc_complexity_exact"]
    if not stat_df.empty:
        sub = stat_df[stat_df["control_strategy"].isin(primary)]
        if not sub.empty:
            agg = sub.groupby("control_strategy").agg(
                mean_eff=("mean_specific_effect", "mean"),
                ci_lo=("ci_lower", "mean"),
                ci_hi=("ci_upper", "mean"),
            ).reindex([c for c in primary if c in sub["control_strategy"].unique()])
            y = np.arange(len(agg))
            err_lo = np.maximum(0.0, agg["mean_eff"] - agg["ci_lo"])
            err_hi = np.maximum(0.0, agg["ci_hi"] - agg["mean_eff"])
            ax.errorbar(
                agg["mean_eff"], y, xerr=[err_lo, err_hi], fmt="o", capsize=4, color="#1a73e8"
            )
            ax.axvline(0.0, color="#d93025", linestyle="--", linewidth=1)
            ax.set_yticks(y)
            ax.set_yticklabels(agg.index)
            ax.set_xlabel("Mean Motif-Specific Probability Drop (95% CI)")
            ax.set_title("Figure C: Composition-Controlled Perturbation Effects")
    outputs["figure_C_controlled_effects"] = _save_fig(fig, fig_dir, "figure_C_controlled_effects")

    # Figure D — Control eligibility rates by strategy
    fig, ax = plt.subplots(figsize=(8, 4.0))
    if not match_df.empty:
        elig_agg = match_df.groupby("control_strategy")["eligibility_rate"].mean().sort_values(ascending=True)
        ax.barh(elig_agg.index, elig_agg.values * 100.0, color="#34a853")
        ax.set_xlabel("Mean Control Eligibility Rate (%)")
        ax.set_xlim(0, 105)
        ax.set_title("Figure D: Control Eligibility Across Matching Strategies")
    outputs["figure_D_control_eligibility"] = _save_fig(fig, fig_dir, "figure_D_control_eligibility")

    # Figure E — Compositional associations (GC content & max homopolymer run vs specific effect)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    if not stat_df.empty and not inv_df.empty:
        u_inv = inv_df.drop_duplicates(subset=["model_name", "consensus_motif"])
        merged = stat_df[stat_df["control_strategy"] == "uniform_random"].merge(
            u_inv, left_on=["model_name", "motif"], right_on=["model_name", "consensus_motif"], how="inner"
        )
        if not merged.empty:
            axes[0].scatter(merged["gc_content"], merged["mean_specific_effect"], alpha=0.65, s=24, color="#1a73e8")
            axes[0].axhline(0.0, color="#d93025", linestyle="--", linewidth=0.8)
            axes[0].set_xlabel("Motif GC Content")
            axes[0].set_ylabel("Mean Specific Effect (Uniform Control)")
            axes[0].set_title("Effect vs. GC Content")

            axes[1].scatter(merged["max_homopolymer_run"], merged["mean_specific_effect"], alpha=0.65, s=24, color="#ea8600")
            axes[1].axhline(0.0, color="#d93025", linestyle="--", linewidth=0.8)
            axes[1].set_xlabel("Max Homopolymer Run Length")
            axes[1].set_ylabel("Mean Specific Effect (Uniform Control)")
            axes[1].set_title("Effect vs. Max Homopolymer Run")
    fig.suptitle("Figure E: Compositional Associations of Candidate Patterns")
    outputs["figure_E_compositional_associations"] = _save_fig(fig, fig_dir, "figure_E_compositional_associations")

    return outputs
