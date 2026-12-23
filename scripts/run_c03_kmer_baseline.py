#!/usr/bin/env python3
"""Run a k-mer frequency baseline (MultinomialNB or LogisticRegression) over one C03 condition."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from viral_cnn.baselines.kmer_baseline import (
    KmerLogisticRegressionClassifier,
    KmerMultinomialNBClassifier,
)
from viral_cnn.baselines.preparation import sha256_file, write_method_condition_manifest
from viral_cnn.utils.logging_utils import log_artifact_path


def _iter_reference_batches(ref_path: Path, batch_size: int) -> Iterator[Tuple[list[str], np.ndarray]]:
    """Stream (sequences, labels) batches from CSV, Parquet file, or Parquet directory."""
    if ref_path.is_dir():
        files = sorted(ref_path.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No parquet partitions found under {ref_path}")
        t0 = time.perf_counter()
        total_rows = 0
        for part_idx, part in enumerate(files, start=1):
            df = pd.read_parquet(part)
            seq_col = "sequence_padded" if "sequence_padded" in df.columns else "sequence"
            lbl_col = "label" if "label" in df.columns else "species_id"
            seqs = df[seq_col].astype(str).tolist()
            lbls = df[lbl_col].to_numpy(dtype=np.int64)
            total_rows += len(seqs)
            for start in range(0, len(seqs), batch_size):
                yield seqs[start : start + batch_size], lbls[start : start + batch_size]
            if part_idx == 1 or part_idx % 16 == 0 or part_idx == len(files):
                elapsed = time.perf_counter() - t0
                print(
                    f"[k-mer] Train partition {part_idx}/{len(files)} | rows={total_rows:,} | elapsed={elapsed:.1f}s",
                    flush=True,
                )
    elif ref_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(ref_path)
        seq_col = "sequence_padded" if "sequence_padded" in df.columns else "sequence"
        lbl_col = "label" if "label" in df.columns else "species_id"
        seqs = df[seq_col].astype(str).tolist()
        lbls = df[lbl_col].to_numpy(dtype=np.int64)
        for start in range(0, len(seqs), batch_size):
            yield seqs[start : start + batch_size], lbls[start : start + batch_size]
    else:
        for chunk in pd.read_csv(ref_path, chunksize=batch_size):
            seq_col = "sequence_padded" if "sequence_padded" in chunk.columns else "sequence"
            lbl_col = "label" if "label" in chunk.columns else "species_id"
            yield chunk[seq_col].astype(str).tolist(), chunk[lbl_col].to_numpy(dtype=np.int64)


def _build_classifier(method: str, k: int, alpha: float, seed: int):
    if method == "Kmer-MultinomialNB":
        return KmerMultinomialNBClassifier(k=k, alpha=alpha)
    if method == "Kmer-LogisticRegression":
        return KmerLogisticRegressionClassifier(k=k, alpha=alpha if alpha < 0.1 else 1e-4, random_state=seed)
    raise ValueError(f"Unsupported k-mer method: {method}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("Kmer-MultinomialNB", "Kmer-LogisticRegression"), required=True)
    parser.add_argument("--train-reference", type=Path, default=None)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--query-manifest", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-classes", type=int, default=13683)
    parser.add_argument("--model-cache", type=Path, default=None)
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="Require an existing --model-cache file and refuse to retrain from --train-reference.",
    )
    parser.add_argument(
        "--resume-incomplete",
        action="store_true",
        help="Allow replacing an existing manifest whose completion is not COMPLETE (e.g. RUNNING or FAILED).",
    )
    args = parser.parse_args()

    for path in (args.queries, args.query_manifest, args.reference_manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.cache_only:
        if not (args.model_cache and args.model_cache.is_file()):
            raise FileNotFoundError(
                f"--cache-only requires an existing cached model file: {args.model_cache}"
            )
    elif not (args.model_cache and args.model_cache.is_file()):
        if args.train_reference is None or not args.train_reference.exists():
            raise FileNotFoundError(
                f"Training reference not found and no cached model available: {args.train_reference}"
            )

    qmeta = json.loads(args.query_manifest.read_text(encoding="utf-8"))
    if qmeta.get("baseline_protocol") != "c03_paired_v1" or qmeta.get("noise_protocol") != "resample_including_original_v1":
        raise ValueError("Input query manifest is not an identified C03 query condition")
    if sha256_file(args.queries) != qmeta.get("query_content_sha256"):
        raise ValueError("Query CSV content does not match the shared query manifest")

    queries = pd.read_csv(args.queries, dtype={"query_id": str})
    qids = queries["query_id"].tolist()
    if not qids or len(qids) != len(set(qids)):
        raise ValueError("Query table must have a nonempty, unique query_id column")

    log_artifact_path("C03 k-mer query CSV", args.queries)
    log_artifact_path("C03 k-mer reference manifest", args.reference_manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rate = float(qmeta["noise_rate"])
    tag = f"noise_{round(rate * 100):02d}"
    manifest_path = args.output_dir / f"manifest_{args.method}_{tag}.json"
    normalized_path = args.output_dir / f"predictions_{args.method}_{tag}.csv"
    if normalized_path.exists() or manifest_path.exists():
        can_resume = False
        if args.resume_incomplete and manifest_path.is_file():
            try:
                existing_meta = json.loads(manifest_path.read_text(encoding="utf-8"))
                if existing_meta.get("completion") != "COMPLETE":
                    can_resume = True
            except Exception:
                can_resume = False
        if not can_resume:
            raise FileExistsError(
                f"Refusing to overwrite C03 condition output under {args.output_dir}; use a fresh run namespace"
            )
        print(
            f"[k-mer] Resuming incomplete condition {tag} (previous manifest status != COMPLETE)",
            flush=True,
        )

    ref_meta = json.loads(args.reference_manifest.read_text(encoding="utf-8"))
    reference = {
        "path": str(args.reference_manifest.resolve()),
        "sha256": sha256_file(args.reference_manifest),
        "source_reference_sha256": ref_meta.get("train_sha256", "unknown"),
    }
    version = f"scikit-learn {sklearn.__version__}; k={args.k}; alpha={args.alpha}"
    command = [sys.executable, *sys.argv]

    write_method_condition_manifest(
        manifest_path,
        method=args.method,
        noise_rate=rate,
        query_manifest=args.query_manifest,
        class_order_sha256=qmeta["class_order_sha256"],
        reference=reference,
        tool_version=version,
        command=command,
        abstention_policy="no valid k-mer => -1",
        completion="RUNNING",
        is_smoke_test=bool(qmeta["is_smoke_test"]),
    )

    try:
        model_cache_sha = None
        if args.model_cache and args.model_cache.is_file():
            log_artifact_path("C03 k-mer cached model", args.model_cache)
            model_cache_sha = sha256_file(args.model_cache)
            with args.model_cache.open("rb") as fh:
                clf = pickle.load(fh)
        else:
            if args.cache_only:
                raise FileNotFoundError(f"Cached model missing under --cache-only: {args.model_cache}")
            log_artifact_path("C03 k-mer train reference", args.train_reference)
            clf = _build_classifier(args.method, k=args.k, alpha=args.alpha, seed=args.seed)
            classes = np.arange(args.num_classes, dtype=np.int64)
            first = True
            for batch_seqs, batch_lbls in _iter_reference_batches(args.train_reference, args.batch_size):
                if first:
                    clf.partial_fit(batch_seqs, batch_lbls, classes=classes)
                    first = False
                else:
                    clf.partial_fit(batch_seqs, batch_lbls)
            if first:
                raise ValueError(f"Training reference {args.train_reference} contained zero rows")
            if args.model_cache:
                args.model_cache.parent.mkdir(parents=True, exist_ok=True)
                with args.model_cache.open("wb") as fh:
                    pickle.dump(clf, fh)
                model_cache_sha = sha256_file(args.model_cache)

        query_seqs = queries["sequence"].astype(str).tolist()
        print(f"[k-mer] Predicting {len(query_seqs):,} queries for {args.method} ({tag})...", flush=True)
        t_pred = time.perf_counter()
        top5_parts = []
        for start in range(0, len(query_seqs), args.batch_size):
            top5_parts.append(clf.predict_top_k(query_seqs[start : start + args.batch_size], top_k=5))
        top5 = np.vstack(top5_parts) if top5_parts else np.empty((0, 5), dtype=np.int64)
        print(f"[k-mer] Prediction complete in {time.perf_counter() - t_pred:.1f}s", flush=True)

        frame = queries[["query_id", "label"]].copy()
        frame["prediction"] = top5[:, 0].astype(int)
        frame["abstention_reason"] = frame["prediction"].map(lambda v: "no_valid_kmer" if v == -1 else "")
        for idx in range(5):
            frame[f"top{idx + 1}"] = top5[:, idx].astype(int)
        frame.to_csv(normalized_path, index=False)

        write_method_condition_manifest(
            manifest_path,
            method=args.method,
            noise_rate=rate,
            query_manifest=args.query_manifest,
            class_order_sha256=qmeta["class_order_sha256"],
            reference=reference,
            tool_version=version,
            command=command,
            abstention_policy="no valid k-mer => -1",
            completion="COMPLETE",
            is_smoke_test=bool(qmeta["is_smoke_test"]),
            output_path=normalized_path,
            execution_details={
                "query_csv_path": str(args.queries.resolve()),
                "query_csv_sha256": sha256_file(args.queries),
                "k": args.k,
                "alpha": args.alpha,
                "seed": args.seed,
                "batch_size": args.batch_size,
                "cache_only": bool(args.cache_only),
                "model_cache_sha256": model_cache_sha,
            },
        )
    except Exception as exc:
        write_method_condition_manifest(
            manifest_path,
            method=args.method,
            noise_rate=rate,
            query_manifest=args.query_manifest,
            class_order_sha256=qmeta["class_order_sha256"],
            reference=reference,
            tool_version=version,
            command=command,
            abstention_policy="no valid k-mer => -1",
            completion="FAILED",
            is_smoke_test=bool(qmeta["is_smoke_test"]),
            error=str(exc),
        )
        raise

    print(f"Predictions: {normalized_path}\nManifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
