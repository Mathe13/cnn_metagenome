#!/usr/bin/env python3
"""Complete remaining C03 Kmer-MultinomialNB noise conditions using an existing cached model.

Inference-only wrapper around scripts/run_c03_kmer_baseline.py:
- Strictly requires --model-cache (e.g. Kmer-MultinomialNB_k6.pkl) to already exist.
- Never retrains the classifier.
- Skips conditions whose manifest already has completion == "COMPLETE".
- Safely resumes interrupted conditions (e.g. noise_02 stuck in RUNNING) via --resume-incomplete.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--c03-dir",
        type=Path,
        default=ROOT / "results_reproduction" / "runs" / "c03-20261107-03" / "c03-baseline-preparation" / "prepared",
        help="Path to the prepared C03 directory containing queries_noise_*.csv and references/.",
    )
    parser.add_argument("--method", choices=("Kmer-MultinomialNB", "Kmer-LogisticRegression"), default="Kmer-MultinomialNB")
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-classes", type=int, default=13683)
    parser.add_argument(
        "--noise-tags",
        nargs="+",
        default=["00", "02", "05", "10", "15"],
        help="Noise condition tags to ensure completed (default: 00 02 05 10 15).",
    )
    parser.add_argument(
        "--model-cache",
        type=Path,
        default=None,
        help="Explicit path to cached model .pkl (default: <c03-dir>/references/<method>_k<k>.pkl).",
    )
    args = parser.parse_args()

    c03_dir = args.c03_dir.resolve()
    ref_manifest = c03_dir / "references" / "reference_manifest.json"
    out_dir = c03_dir / "comparison_results"
    model_cache = (args.model_cache or (c03_dir / "references" / f"{args.method}_k{args.k}.pkl")).resolve()

    if not model_cache.is_file():
        raise FileNotFoundError(
            f"Cached model not found: {model_cache}. Refusing to retrain; run full 09b fit first."
        )
    if not ref_manifest.is_file():
        raise FileNotFoundError(f"Reference manifest not found: {ref_manifest}")

    runner = ROOT / "scripts" / "run_c03_kmer_baseline.py"
    t_total = time.perf_counter()
    completed = []

    for tag in args.noise_tags:
        man_path = out_dir / f"manifest_{args.method}_noise_{tag}.json"
        pred_path = out_dir / f"predictions_{args.method}_noise_{tag}.csv"
        if man_path.is_file() and pred_path.is_file():
            try:
                meta = json.loads(man_path.read_text(encoding="utf-8"))
                if meta.get("completion") == "COMPLETE":
                    print(f"[SKIP] noise_{tag} already COMPLETE: {man_path}", flush=True)
                    completed.append(tag)
                    continue
            except Exception:
                pass

        cmd = [
            sys.executable,
            str(runner),
            "--method", args.method,
            "--queries", str(c03_dir / f"queries_noise_{tag}.csv"),
            "--query-manifest", str(c03_dir / f"query_manifest_noise_{tag}.json"),
            "--reference-manifest", str(ref_manifest),
            "--output-dir", str(out_dir),
            "--k", str(args.k),
            "--alpha", str(args.alpha),
            "--batch-size", str(args.batch_size),
            "--seed", str(args.seed),
            "--num-classes", str(args.num_classes),
            "--model-cache", str(model_cache),
            "--cache-only",
            "--resume-incomplete",
        ]
        print(f"\n[RUN] Starting cache-only inference for {args.method} noise_{tag}...", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"run_c03_kmer_baseline.py failed for noise_{tag} (exit={proc.returncode})")
        print(f"[DONE] noise_{tag} finished in {time.perf_counter() - t0:.1f}s", flush=True)
        completed.append(tag)

    print(
        f"\nAll requested conditions completed ({len(completed)}/{len(args.noise_tags)}: {completed}) "
        f"in {time.perf_counter() - t_total:.1f}s.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
