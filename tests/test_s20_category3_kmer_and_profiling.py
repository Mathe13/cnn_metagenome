"""Contract tests for S20: k-mer C03 baseline, lightweight notebooks (09b/01b), and extended profiling."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from viral_cnn.baselines.overlap import inspect_c03_package, load_prepared_baseline_benchmark
from viral_cnn.baselines.preparation import prepare_queries, sha256_file, write_method_condition_manifest
from viral_cnn.models.registry import build_registered_model
from viral_cnn.reporting.transformations import transform_table_2_profiling
from viral_cnn.training.profiler import profile_inference_model


def _make_synthetic_c03_package(root: Path, *, include_kmer: bool = False) -> Path:
    """Build a valid empirical C03 fixture with 35 (or 40 with k-mer) complete conditions."""
    mapping = pd.DataFrame({"species": [f"species_{i}" for i in range(13683)], "id": np.arange(1, 13684)})
    mapping_path = root / "species_name_ids.csv"
    mapping.to_csv(mapping_path, index=False)

    seqs = [
        "AAAAAA" * 40 + "CCCCCC" * 40 + "ACGTACGT" * 4,
        "CCCCCC" * 40 + "GGGGGG" * 40 + "TGCATGCA" * 4,
        "GGGGGG" * 40 + "TTTTTT" * 40 + "GCTAGCTA" * 4,
    ]
    train_path = root / "train.csv"
    test_path = root / "test.csv"
    pd.DataFrame({"label": [0, 1, 2], "sequence": seqs}).to_csv(train_path, index=False)
    pd.DataFrame({"query_id": ["q0", "q1", "q2"], "label": [0, 1, 2], "sequence": seqs}).to_csv(test_path, index=False)

    prep_dir = root / "prepared"
    prep_info = prepare_queries(
        train_path,
        test_path,
        prep_dir,
        class_order_path=mapping_path,
        is_smoke_test=False,
    )
    # Mark preparation_manifest status COMPLETE if needed
    prep_manifest_path = prep_dir / "preparation_manifest.json"
    prep_meta = json.loads(prep_manifest_path.read_text(encoding="utf-8"))
    prep_meta["status"] = "COMPLETE"
    prep_manifest_path.write_text(json.dumps(prep_meta, indent=2) + "\n", encoding="utf-8")
    prep_sha = sha256_file(prep_manifest_path)

    # Update query manifests' preparation_manifest sha256 to match
    for tag in ("00", "02", "05", "10", "15"):
        qm_path = prep_dir / f"query_manifest_noise_{tag}.json"
        qm = json.loads(qm_path.read_text(encoding="utf-8"))
        qm["preparation_manifest"]["sha256"] = prep_sha
        qm_path.write_text(json.dumps(qm, indent=2) + "\n", encoding="utf-8")

    # Reference manifest + database build manifest
    ref_dir = prep_dir / "references"
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_manifest = ref_dir / "reference_manifest.json"
    ref_manifest.write_text(
        json.dumps(
            {
                "baseline_protocol": "c03_paired_v1",
                "is_smoke_test": False,
                "class_order_sha256": prep_info["class_order_sha256"],
                "train_sha256": sha256_file(train_path),
                "train_path": str(train_path.resolve()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    kraken_db_dir = ref_dir / "kraken_db"
    kraken_db_dir.mkdir(parents=True, exist_ok=True)
    blast_prefix = ref_dir / "blast_db"
    db_files = [kraken_db_dir / n for n in ("hash.k2d", "opts.k2d", "taxo.k2d")] + [
        Path(str(blast_prefix) + ext) for ext in (".nhr", ".nin", ".nsq")
    ]
    output_sha = {}
    for df_path in db_files:
        df_path.write_text("dummy", encoding="utf-8")
        output_sha[str(df_path.resolve())] = sha256_file(df_path)
    db_manifest = ref_dir / "database_build_manifest.json"
    db_manifest.write_text(
        json.dumps(
            {
                "baseline_protocol": "c03_paired_v1",
                "state": "COMPLETE",
                "is_smoke_test": False,
                "reference_manifest": str(ref_manifest.resolve()),
                "reference_manifest_sha256": sha256_file(ref_manifest),
                "kraken_db": str(kraken_db_dir.resolve()),
                "blast_db_prefix": str(blast_prefix.resolve()),
                "output_sha256": output_sha,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    comp_dir = prep_dir / "comparison_results"
    comp_dir.mkdir(parents=True, exist_ok=True)
    base_ref_info = {
        "path": str(ref_manifest.resolve()),
        "sha256": sha256_file(ref_manifest),
        "source_reference_sha256": sha256_file(train_path),
    }

    methods = [
        "resnet_clean_species",
        "resnet_noise_species",
        "convnext_zero_species",
        "convnext_transfer_species",
        "convnext_noise_species",
        "Kraken2-flat",
        "BLASTN",
    ]
    if include_kmer:
        methods.append("Kmer-MultinomialNB")

    rates = [(0.0, "00"), (0.02, "02"), (0.05, "05"), (0.10, "10"), (0.15, "15")]
    for method in methods:
        for rate, tag in rates:
            qm_path = prep_dir / f"query_manifest_noise_{tag}.json"
            pred_path = comp_dir / f"predictions_{method}_noise_{tag}.csv"
            man_path = comp_dir / f"manifest_{method}_noise_{tag}.json"
            df = pd.DataFrame(
                {
                    "query_id": ["q0", "q1", "q2"],
                    "label": [0, 1, 2],
                    "prediction": [0, 1, 2],
                    "abstention_reason": ["", "", ""],
                    "top1": [0, 1, 2],
                    "top2": [1, 2, 0],
                    "top3": [2, 0, 1],
                    "top4": [3, 3, 3],
                    "top5": [4, 4, 4],
                }
            )
            df.to_csv(pred_path, index=False)
            policy = {
                "Kraken2-flat": "Kraken U/root => -1",
                "BLASTN": "completed BLASTN with no hit => -1",
                "Kmer-MultinomialNB": "no valid k-mer => -1",
            }.get(method, "none (closed-set softmax)")
            if method in {"Kraken2-flat", "BLASTN"}:
                ref_info = {
                    **base_ref_info,
                    "database_path": str(kraken_db_dir.resolve() if method == "Kraken2-flat" else blast_prefix.resolve()),
                    "database_build_manifest": {"path": str(db_manifest.resolve()), "sha256": sha256_file(db_manifest)},
                }
            else:
                ref_info = dict(base_ref_info)
            qcsv_path = prep_dir / f"queries_noise_{tag}.csv"
            qfasta_path = prep_dir / f"queries_noise_{tag}.fasta"
            exec_details = {
                "query_csv_path": str(qcsv_path.resolve()),
                "query_csv_sha256": sha256_file(qcsv_path),
            }
            if method in {"Kraken2-flat", "BLASTN"}:
                exec_details["query_fasta_path"] = str(qfasta_path.resolve())
                exec_details["query_fasta_sha256"] = sha256_file(qfasta_path)
            extra_kwargs = {}
            if method not in {"Kraken2-flat", "BLASTN", "Kmer-MultinomialNB"}:
                ckpt_file = ref_dir / f"{method}.pt"
                if not ckpt_file.exists():
                    ckpt_file.write_bytes(b"dummy-ckpt-" + method.encode("ascii"))
                extra_kwargs["model_variant"] = method
                extra_kwargs["checkpoint_path"] = ckpt_file
            write_method_condition_manifest(
                man_path,
                method=method,
                noise_rate=rate,
                query_manifest=qm_path,
                class_order_sha256=prep_info["class_order_sha256"],
                reference=ref_info,
                tool_version="test-v1",
                command=["test-cmd", method],
                abstention_policy=policy,
                completion="COMPLETE",
                is_smoke_test=False,
                output_path=pred_path,
                execution_details=exec_details,
                **extra_kwargs,
            )
    return prep_dir


class TestS20Category3KmerAndProfiling(unittest.TestCase):
    # ------------------------------------------------------------------
    # S1: k-mer frequency classifiers
    # ------------------------------------------------------------------

    def test_c01_kmer_multinomial_nb_fit_partial_fit_and_top5(self):
        from viral_cnn.baselines.kmer_baseline import KmerMultinomialNBClassifier

        seqs = [
            "AAAAAA" * 20,
            "CCCCCC" * 20,
            "GGGGGG" * 20,
            "TTTTTT" * 20,
            "ACGTAC" * 20,
            "TGCATG" * 20,
        ]
        labels = [0, 1, 2, 3, 4, 5]

        clf_fit = KmerMultinomialNBClassifier(k=6, alpha=1.0).fit(seqs, labels)
        preds = clf_fit.predict(seqs)
        top5 = clf_fit.predict_top_k(seqs, top_k=5)
        self.assertEqual(preds.shape, (6,))
        self.assertEqual(preds.dtype, np.int64)
        self.assertEqual(top5.shape, (6, 5))
        self.assertEqual(top5.dtype, np.int64)
        self.assertTrue(np.array_equal(top5[:, 0], preds))
        self.assertTrue(np.array_equal(preds, np.asarray(labels, dtype=np.int64)))

        # Streaming partial_fit across 2 batches
        clf_stream = KmerMultinomialNBClassifier(k=6, alpha=1.0)
        all_classes = np.asarray(labels, dtype=np.int64)
        clf_stream.partial_fit(seqs[:3], labels[:3], classes=all_classes)
        clf_stream.partial_fit(seqs[3:], labels[3:])
        stream_preds = clf_stream.predict(seqs)
        stream_top5 = clf_stream.predict_top_k(seqs, top_k=5)
        self.assertTrue(np.array_equal(stream_preds, preds))
        self.assertTrue(np.array_equal(stream_top5[:, 0], stream_preds))

    def test_c02_kmer_logistic_regression_fit_partial_fit_and_top5(self):
        from viral_cnn.baselines.kmer_baseline import KmerLogisticRegressionClassifier

        seqs = [
            "AAAAAA" * 20,
            "CCCCCC" * 20,
            "GGGGGG" * 20,
            "TTTTTT" * 20,
            "ACGTAC" * 20,
            "TGCATG" * 20,
        ] * 4
        labels = [0, 1, 2, 3, 4, 5] * 4

        clf1 = KmerLogisticRegressionClassifier(k=6, random_state=42).fit(seqs, labels)
        clf2 = KmerLogisticRegressionClassifier(k=6, random_state=42).fit(seqs, labels)
        p1 = clf1.predict(seqs[:6])
        p2 = clf2.predict(seqs[:6])
        top5 = clf1.predict_top_k(seqs[:6], top_k=5)
        self.assertEqual(p1.shape, (6,))
        self.assertEqual(p1.dtype, np.int64)
        self.assertTrue(np.array_equal(p1, p2))
        self.assertEqual(top5.shape, (6, 5))
        self.assertEqual(top5.dtype, np.int64)
        self.assertTrue(np.array_equal(top5[:, 0], p1))

        clf_stream = KmerLogisticRegressionClassifier(k=6, random_state=42)
        all_classes = np.arange(6, dtype=np.int64)
        clf_stream.partial_fit(seqs[:12], labels[:12], classes=all_classes)
        clf_stream.partial_fit(seqs[12:], labels[12:])
        sp = clf_stream.predict(seqs[:6])
        self.assertEqual(sp.shape, (6,))
        self.assertEqual(sp.dtype, np.int64)

    def test_c03_kmer_abstention_on_no_valid_kmers(self):
        from viral_cnn.baselines.kmer_baseline import (
            KmerLogisticRegressionClassifier,
            KmerMultinomialNBClassifier,
        )

        seqs = ["AAAAAA" * 10, "CCCCCC" * 10, "GGGGGG" * 10] * 2
        labels = [0, 1, 2] * 2
        invalid_seqs = ["N" * 64, "_" * 64, "ACN_TG" * 5]

        for cls in (KmerMultinomialNBClassifier, KmerLogisticRegressionClassifier):
            clf = cls(k=6).fit(seqs, labels)
            preds = clf.predict(invalid_seqs)
            top5 = clf.predict_top_k(invalid_seqs, top_k=5)
            self.assertTrue(np.all(preds == -1), f"{cls.__name__} did not abstain with -1")
            self.assertTrue(np.all(top5 == -1), f"{cls.__name__} top5 did not abstain with -1")

    def test_c04_kmer_validation_errors(self):
        from viral_cnn.baselines.kmer_baseline import (
            KmerLogisticRegressionClassifier,
            KmerMultinomialNBClassifier,
        )

        for cls in (KmerMultinomialNBClassifier, KmerLogisticRegressionClassifier):
            with self.assertRaises(ValueError):
                cls(k=0)
            clf = cls(k=4)
            with self.assertRaises(ValueError):
                clf.fit(["ACGTACGT", "TTTTAAAA"], [0])
            with self.assertRaises(ValueError):
                clf.partial_fit(["ACGTACGT"], [0, 1], classes=np.array([0, 1]))

    def test_c05_kmer_extraction_case_insensitive_and_ignores_non_acgt(self):
        from viral_cnn.baselines.kmer_baseline import extract_kmer_counts_matrix

        upper = extract_kmer_counts_matrix(["ACGTACGT___NNN"], k=4)
        lower = extract_kmer_counts_matrix(["acgtacgt___nnn"], k=4)
        self.assertEqual(upper.shape, (1, 256))
        self.assertTrue(np.array_equal(upper.toarray(), lower.toarray()))
        self.assertEqual(int(upper.sum()), 5)

    # ------------------------------------------------------------------
    # S2: C03 CLI, overlap validation, config, notebooks 09b and 09
    # ------------------------------------------------------------------

    def test_c06_cli_kmer_baseline_complete_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prep_dir = _make_synthetic_c03_package(root, include_kmer=False)
            out_dir = prep_dir / "comparison_results"
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "run_c03_kmer_baseline.py"),
                "--method",
                "Kmer-MultinomialNB",
                "--train-reference",
                str(root / "train.csv"),
                "--queries",
                str(prep_dir / "queries_noise_00.csv"),
                "--query-manifest",
                str(prep_dir / "query_manifest_noise_00.json"),
                "--reference-manifest",
                str(prep_dir / "references" / "reference_manifest.json"),
                "--output-dir",
                str(out_dir),
                "--k",
                "4",
                "--alpha",
                "1.0",
            ]
            proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
            self.assertEqual(proc.returncode, 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

            pred_csv = out_dir / "predictions_Kmer-MultinomialNB_noise_00.csv"
            man_json = out_dir / "manifest_Kmer-MultinomialNB_noise_00.json"
            self.assertTrue(pred_csv.is_file())
            self.assertTrue(man_json.is_file())

            df = pd.read_csv(pred_csv)
            expected_cols = ["query_id", "label", "prediction", "abstention_reason", "top1", "top2", "top3", "top4", "top5"]
            self.assertEqual(list(df.columns), expected_cols)

            man = json.loads(man_json.read_text(encoding="utf-8"))
            self.assertEqual(man["completion"], "COMPLETE")
            self.assertEqual(man["abstention_policy"], "no valid k-mer => -1")
            self.assertEqual(man["output_sha256"], sha256_file(pred_csv))

    def test_c07_cli_kmer_baseline_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prep_dir = _make_synthetic_c03_package(root, include_kmer=True)
            out_dir = prep_dir / "comparison_results"
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "run_c03_kmer_baseline.py"),
                "--method",
                "Kmer-MultinomialNB",
                "--train-reference",
                str(root / "train.csv"),
                "--queries",
                str(prep_dir / "queries_noise_00.csv"),
                "--query-manifest",
                str(prep_dir / "query_manifest_noise_00.json"),
                "--reference-manifest",
                str(prep_dir / "references" / "reference_manifest.json"),
                "--output-dir",
                str(out_dir),
                "--k",
                "4",
            ]
            proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("FileExistsError", proc.stderr)

    def test_c08_cli_kmer_baseline_rejects_bad_manifest_or_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prep_dir = _make_synthetic_c03_package(root, include_kmer=False)
            out_dir = root / "out_bad"
            bad_manifest = root / "bad_query_manifest.json"
            qm = json.loads((prep_dir / "query_manifest_noise_00.json").read_text(encoding="utf-8"))
            qm["query_content_sha256"] = "0" * 64
            bad_manifest.write_text(json.dumps(qm), encoding="utf-8")

            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "run_c03_kmer_baseline.py"),
                "--method",
                "Kmer-MultinomialNB",
                "--train-reference",
                str(root / "train.csv"),
                "--queries",
                str(prep_dir / "queries_noise_00.csv"),
                "--query-manifest",
                str(bad_manifest),
                "--reference-manifest",
                str(prep_dir / "references" / "reference_manifest.json"),
                "--output-dir",
                str(out_dir),
                "--k",
                "4",
            ]
            proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse((out_dir / "manifest_Kmer-MultinomialNB_noise_00.json").exists())

    def test_c09_inspect_c03_package_40_conditions_with_kmer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prep_dir = _make_synthetic_c03_package(root, include_kmer=True)
            methods_8 = [
                "resnet50_species",
                "resnet_noise_species",
                "convnext_zero_species",
                "convnext_transfer_species",
                "convnext_noise_species",
                "Kraken2-flat",
                "BLASTN",
                "Kmer-MultinomialNB",
            ]
            report = inspect_c03_package(prep_dir, methods=methods_8)
            self.assertEqual(report["status"], "READY", f"Unexpected error: {report.get('error')}")
            self.assertEqual(report["method_condition_count"], 40)

    def test_c10_inspect_c03_package_preserves_35_conditions_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prep_dir = _make_synthetic_c03_package(root, include_kmer=False)
            report = inspect_c03_package(prep_dir)
            self.assertEqual(report["status"], "READY", f"Unexpected error: {report.get('error')}")
            self.assertEqual(report["method_condition_count"], 35)

    def test_c11_config_and_notebooks_09b_09_kmer_integration(self):
        cfg = yaml.safe_load((ROOT / "configs" / "baseline_c03.yaml").read_text(encoding="utf-8"))
        self.assertIn("Kmer-MultinomialNB", cfg.get("methods", []))

        nb09_path = ROOT / "notebooks" / "reproduction" / "short" / "09_benchmark_cnns_kraken2_blast_overlap.ipynb"
        nb09_text = nb09_path.read_text(encoding="utf-8")
        self.assertIn("Kmer-MultinomialNB", nb09_text)

        nb09b_path = ROOT / "notebooks" / "reproduction" / "short" / "09b_kmer_baseline_c03.ipynb"
        self.assertTrue(nb09b_path.is_file(), "09b_kmer_baseline_c03.ipynb missing")
        nb09b = json.loads(nb09b_path.read_text(encoding="utf-8"))
        old_remote = os.environ.get("REMOTE_SERVER")
        old_smoke = os.environ.get("SMOKE_TEST")
        os.environ["REMOTE_SERVER"] = "False"
        os.environ["SMOKE_TEST"] = "1"
        try:
            ns = {"__name__": "__main__"}
            for idx, cell in enumerate(nb09b["cells"]):
                if cell.get("cell_type") == "code":
                    exec("".join(cell.get("source", [])), ns)
        finally:
            if old_remote is None:
                os.environ.pop("REMOTE_SERVER", None)
            else:
                os.environ["REMOTE_SERVER"] = old_remote
            if old_smoke is None:
                os.environ.pop("SMOKE_TEST", None)
            else:
                os.environ["SMOKE_TEST"] = old_smoke

    # ------------------------------------------------------------------
    # S3: Extended profiling, Table 2 transformation, and notebook 01b
    # ------------------------------------------------------------------

    def test_c12_profile_inference_model_cpu_metadata(self):
        model = build_registered_model("resnet_clean_species")
        prof = profile_inference_model(model, input_size=(2, 512), device="cpu", num_warmup=1, num_runs=1)
        self.assertEqual(prof["device_name"], "cpu")
        self.assertEqual(prof["precision"], "fp32")
        self.assertEqual(prof["pytorch_version"], torch.__version__)
        self.assertEqual(prof["peak_vram_mb"], 0.0)

    def test_c13_profile_inference_model_cuda_amp(self):
        model = build_registered_model("resnet_clean_species")
        fake_dev = torch.device("cuda:0")
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "synchronize", return_value=None),
            patch.object(torch.cuda, "reset_peak_memory_stats") as mock_reset,
            patch.object(torch.cuda, "max_memory_allocated", return_value=512 * 1024 * 1024),
            patch.object(torch.cuda, "get_device_name", return_value="NVIDIA Mock GPU"),
            patch.object(torch.nn.Module, "to", return_value=model),
            patch.object(torch, "randint", return_value=torch.zeros((2, 512), dtype=torch.long)),
            patch("torch.amp.autocast") as mock_autocast,
        ):
            mock_autocast.return_value.__enter__.return_value = None
            mock_autocast.return_value.__exit__.return_value = False
            prof = profile_inference_model(
                model,
                input_size=(2, 512),
                device=fake_dev,
                num_warmup=1,
                num_runs=1,
                use_amp=True,
            )
        mock_reset.assert_called()
        mock_autocast.assert_called()
        self.assertEqual(prof["device_name"], "NVIDIA Mock GPU")
        self.assertEqual(prof["precision"], "amp")
        self.assertEqual(prof["pytorch_version"], torch.__version__)
        self.assertEqual(prof["peak_vram_mb"], 512.0)

    def test_c14_profile_inference_model_cuda_fp32(self):
        model = build_registered_model("resnet_clean_species")
        fake_dev = torch.device("cuda:0")
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "synchronize", return_value=None),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch.object(torch.cuda, "max_memory_allocated", return_value=256 * 1024 * 1024),
            patch.object(torch.cuda, "get_device_name", return_value="NVIDIA Mock GPU"),
            patch.object(torch.nn.Module, "to", return_value=model),
            patch.object(torch, "randint", return_value=torch.zeros((2, 512), dtype=torch.long)),
        ):
            prof = profile_inference_model(
                model,
                input_size=(2, 512),
                device=fake_dev,
                num_warmup=1,
                num_runs=1,
                use_amp=False,
            )
        self.assertEqual(prof["device_name"], "NVIDIA Mock GPU")
        self.assertEqual(prof["precision"], "fp32")
        self.assertEqual(prof["pytorch_version"], torch.__version__)
        self.assertEqual(prof["peak_vram_mb"], 256.0)

    def test_c15_transform_table_2_preserves_extended_profiling(self):
        raw = pd.DataFrame(
            [
                {
                    "model_name": "resnet_clean_species",
                    "backbone_params": 15955584,
                    "head_params": 28036467,
                    "total_params": 43992051,
                    "size_mb": 168.02,
                    "peak_vram_mb": 1024.5,
                    "avg_latency_ms": 5.36,
                    "throughput_seq_sec": 5960.8,
                    "device_name": "NVIDIA RTX 4090",
                    "precision": "amp",
                    "pytorch_version": "2.6.0",
                }
            ]
        )
        out = transform_table_2_profiling(raw, {})
        self.assertEqual(float(out.loc[0, "peak_vram_mb"]), 1024.5)
        self.assertEqual(out.loc[0, "device_name"], "NVIDIA RTX 4090")
        self.assertEqual(out.loc[0, "precision"], "amp")
        self.assertEqual(out.loc[0, "pytorch_version"], "2.6.0")

    def test_c16_transform_table_2_legacy_size_mb_fallback(self):
        raw = pd.DataFrame(
            [
                {
                    "model_name": "resnet_clean_species",
                    "backbone_params": 15955584,
                    "head_params": 28036467,
                    "total_params": 43992051,
                    "size_mb": 168.02,
                    "avg_latency_ms": 5.36,
                    "throughput_seq_sec": 5960.8,
                }
            ]
        )
        out = transform_table_2_profiling(raw, {})
        self.assertEqual(float(out.loc[0, "peak_vram_mb"]), 168.02)

    def test_c17_notebook_01b_profiling_smoke_execution(self):
        nb_path = ROOT / "notebooks" / "reproduction" / "short" / "01b_profiling_gpu_and_vram.ipynb"
        self.assertTrue(nb_path.is_file(), "01b_profiling_gpu_and_vram.ipynb missing")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        old_remote = os.environ.get("REMOTE_SERVER")
        old_smoke = os.environ.get("SMOKE_TEST")
        os.environ["REMOTE_SERVER"] = "False"
        os.environ["SMOKE_TEST"] = "1"
        try:
            ns = {"__name__": "__main__"}
            for cell in nb["cells"]:
                if cell.get("cell_type") == "code":
                    exec("".join(cell.get("source", [])), ns)
        finally:
            if old_remote is None:
                os.environ.pop("REMOTE_SERVER", None)
            else:
                os.environ["REMOTE_SERVER"] = old_remote
            if old_smoke is None:
                os.environ.pop("SMOKE_TEST", None)
            else:
                os.environ["SMOKE_TEST"] = old_smoke

        out_dir = Path(ns["output_dir"])
        self.assertTrue((out_dir / "table2_profiling.csv").is_file())
        self.assertTrue((out_dir / "manifest.json").is_file())
        df = pd.read_csv(out_dir / "table2_profiling.csv")
        for col in ("device_name", "precision", "pytorch_version", "peak_vram_mb"):
            self.assertIn(col, df.columns)
        self.assertEqual(len(df), 7)
        man = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(man["status"], "COMPLETE")


if __name__ == "__main__":
    unittest.main()
