#!/usr/bin/env python3
"""CLI entrypoint for Composition-Controlled Motif Perturbation (Note 41).

Supports smoke, pilot, extended, large, and full profiles with deterministic
resume, baseline caching, and full 13-artifact + Figure A-E generation.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from viral_cnn.interpretability.composition_controls import (
    DEFAULT_CONTROL_STRATEGIES,
    PROFILE_FRAGMENT_COUNTS,
    run_composition_controlled_experiment,
)
from viral_cnn.interpretability.composition_figures import generate_all_composition_figures
from viral_cnn.models.builder import build_model
from viral_cnn.models.registry import get_model_spec, load_registered_model
from viral_cnn.notebook_runtime import log_artifact_path, resolve_split_files, setup_notebook_runtime

DEFAULT_SPECIES_VARIANTS = [
    "resnet_clean_species",
    "resnet_noise_species",
    "convnext_zero_species",
    "convnext_transfer_species",
    "convnext_noise_species",
]


def _encode_sequence_str(seq: str, max_len: int = 512) -> np.ndarray:
    arr = np.full(max_len, 4, dtype=np.int64)
    mapping = {"A": 0, "C": 1, "G": 2, "T": 3}
    for i, ch in enumerate(seq[:max_len].upper()):
        arr[i] = mapping.get(ch, 4)
    return arr


def _load_test_fragments_from_parquets(
    parquet_dir: Path,
    max_scan_rows: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    files = resolve_split_files(parquet_dir, split_name="test")
    log_artifact_path("species test parquet split", files, extra=f"n_files={len(files)}")
    seqs_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []
    fids: List[str] = []
    loaded = 0
    for fpath in files:
        pf = pq.ParquetFile(fpath)
        fname = Path(fpath).name
        row_offset = 0
        for batch in pf.iter_batches(batch_size=8192, columns=["sequence_padded", "label"]):
            df = batch.to_pandas()
            if max_scan_rows is not None and loaded + len(df) > max_scan_rows:
                df = df.iloc[: max_scan_rows - loaded]
            encoded = np.stack([_encode_sequence_str(s) for s in df["sequence_padded"].astype(str)], axis=0)
            seqs_list.append(encoded)
            labels_list.append(df["label"].to_numpy(dtype=np.int64))
            fids.extend([f"{fname}:{row_offset + i}" for i in range(len(df))])
            row_offset += len(df)
            loaded += len(df)
            if max_scan_rows is not None and loaded >= max_scan_rows:
                break
        if max_scan_rows is not None and loaded >= max_scan_rows:
            break
    return np.concatenate(seqs_list, axis=0), np.concatenate(labels_list, axis=0), fids


def _build_smoke_fixture(
    variants: List[str],
    n_fragments: int = 64,
    seed: int = 42,
) -> Tuple[Dict[str, torch.nn.Module], np.ndarray, np.ndarray, List[str]]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    models: Dict[str, torch.nn.Module] = {}
    for v in variants:
        arch = "resnet50_1d" if "resnet" in v else "convnext_tiny_1d"
        models[v] = build_model(arch, num_classes=8, max_seq_len=512, dropout_rate=0.5)
        models[v].eval()

    seqs = rng.integers(0, 4, size=(n_fragments, 512), dtype=np.int64)
    # Plant a few filter consensus motifs so smoke run exercises non-empty hits & controls
    first_motifs = []
    from viral_cnn.interpretability.motifs import extract_first_layer_motifs
    for m in models.values():
        first_motifs.extend(list(extract_first_layer_motifs(m, consensus_rule="max_positive").keys())[:2])
    base_to_idx = {"A": 0, "C": 1, "G": 2, "T": 3}
    for i in range(n_fragments):
        motif = first_motifs[i % len(first_motifs)]
        tok = np.array([base_to_idx[c] for c in motif], dtype=np.int64)
        seqs[i, 20:27] = tok
        # Also plant a GC-matched non-overlapping copy
        seqs[i, 120:127] = tok[::-1]
    labels = np.array([i % 8 for i in range(n_fragments)], dtype=np.int64)
    fids = [f"smoke_frag_{i:05d}" for i in range(n_fragments)]
    return models, seqs, labels, fids


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run composition-controlled motif perturbation experiment.")
    p.add_argument("--config", type=str, default=str(REPO_ROOT / "configs" / "motif_composition_controls.yaml"))
    p.add_argument("--profile", type=str, default="pilot", choices=list(PROFILE_FRAGMENT_COUNTS.keys()))
    p.add_argument("--smoke-test", action="store_true", help="Run on synthetic smoke fixtures")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--max-fragments", type=int, default=None)
    p.add_argument("--variants", type=str, default=None, help="Comma-separated model variants")
    p.add_argument("--controls", type=str, default=None, help="Comma-separated control strategies")
    p.add_argument("--n-repeats", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--skip-figures", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    is_smoke = bool(args.smoke_test or args.profile == "smoke")
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    n_repeats = args.n_repeats if args.n_repeats is not None else int(cfg.get("n_repeats", 5))
    batch_size = args.batch_size if args.batch_size is not None else int(cfg.get("batch_size", 256))
    variants = (
        [v.strip() for v in args.variants.split(",") if v.strip()]
        if args.variants else list(cfg.get("model_variants", DEFAULT_SPECIES_VARIANTS))
    )
    controls = (
        [c.strip() for c in args.controls.split(",") if c.strip()]
        if args.controls else list(cfg.get("control_strategies", DEFAULT_CONTROL_STRATEGIES))
    )

    run_id = args.run_id or f"c08-motifs-{args.profile}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (REPO_ROOT / "results_reproduction" / "runs" / run_id / "07b_composition_controlled_motifs")
    )

    if is_smoke:
        n_frags = args.max_fragments or int(cfg["profiles"]["smoke"]["max_test_fragments"])
        models, seqs, labels, fids = _build_smoke_fixture(variants, n_fragments=n_frags, seed=seed)
        device = torch.device("cpu")
        ckpt_paths: Dict[str, str] = {}
        dataset_ref = "synthetic_smoke_fixture"
    else:
        ctx = setup_notebook_runtime(smoke_test=False)
        device = ctx.device
        species_dir = Path(ctx.topology.paths["short"]["species_parquet_dir"])
        seqs, labels, fids = _load_test_fragments_from_parquets(species_dir)
        models = {}
        ckpt_paths = {}
        for v in variants:
            spec = get_model_spec(v)
            ckpt_path = Path(ctx.data_root) / spec.checkpoint_rel_path
            log_artifact_path(f"checkpoint ({v})", ckpt_path)
            m = load_registered_model(v, checkpoint_path=ckpt_path, device=device)
            models[v] = m
            ckpt_paths[v] = str(ckpt_path)
        dataset_ref = str(species_dir)

    if args.max_fragments is not None:
        PROFILE_FRAGMENT_COUNTS[args.profile] = args.max_fragments

    manifest = run_composition_controlled_experiment(
        models_dict=models,
        sequences=seqs,
        labels=labels,
        fragment_ids=fids,
        output_dir=out_dir,
        run_id=run_id,
        run_profile=args.profile,
        is_smoke_test=is_smoke,
        control_strategies=controls,
        n_repeats=n_repeats,
        seed=seed,
        batch_size=batch_size,
        device=device,
        use_amp=bool(args.amp or cfg.get("use_amp", False)),
        checkpoint_paths=ckpt_paths,
        dataset_ref=dataset_ref,
        resume_run=args.resume,
        n_boot=100 if is_smoke else int(cfg.get("n_bootstrap", 500)),
    )

    if not args.skip_figures:
        figs = generate_all_composition_figures(out_dir)
        print(f"Generated {len(figs)} figures in {out_dir / 'figures'}")

    print(json.dumps({
        "run_id": manifest["run_id"],
        "status": manifest["status"],
        "is_smoke_test": manifest["is_smoke_test"],
        "publication_eligible": manifest["publication_eligible"],
        "output_dir": str(out_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
