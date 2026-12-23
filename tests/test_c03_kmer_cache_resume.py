"""Contract tests for cache-only inference and incomplete-run resume in C03 k-mer baseline."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from viral_cnn.baselines.preparation import prepare_queries, sha256_file

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_c03_kmer_baseline.py"
COMPLETER = ROOT / "scripts" / "complete_c03_kmer_from_cache.py"


class TestC03KmerCacheResume(unittest.TestCase):
    """Verify --cache-only and --resume-incomplete contracts without retraining."""

    def _build_fixture(self, tmp_root: Path):
        mapping_path = tmp_root / "species_name_ids.csv"
        pd.DataFrame({"species": [f"sp_{i}" for i in range(13683)], "id": np.arange(1, 13684)}).to_csv(mapping_path, index=False)
        seqs = [
            "AAAAAA" * 10 + "CCCCCC" * 10,
            "GGGGGG" * 10 + "TTTTTT" * 10,
            "ACGTAC" * 10 + "TGCATG" * 10,
        ]
        train_csv = tmp_root / "train.csv"
        test_csv = tmp_root / "test.csv"
        pd.DataFrame({"label": [0, 1, 2], "sequence": seqs}).to_csv(train_csv, index=False)
        pd.DataFrame({"query_id": ["q0", "q1", "q2"], "label": [0, 1, 2], "sequence": seqs}).to_csv(test_csv, index=False)
        c03_dir = tmp_root / "prepared"
        prep = prepare_queries(train_csv, test_csv, c03_dir, class_order_path=mapping_path, is_smoke_test=True)
        ref_dir = c03_dir / "references"
        ref_dir.mkdir(parents=True, exist_ok=True)
        ref_manifest = ref_dir / "reference_manifest.json"
        ref_manifest.write_text(
            json.dumps({
                "baseline_protocol": "c03_paired_v1",
                "is_smoke_test": True,
                "class_order_sha256": prep["class_order_sha256"],
                "train_sha256": sha256_file(train_csv),
                "train_path": str(train_csv.resolve()),
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        return train_csv, c03_dir, ref_manifest

    def test_cache_only_refuses_missing_cache(self):
        """--cache-only must fail immediately when model cache does not exist."""
        with tempfile.TemporaryDirectory(prefix="c03-kmer-cache-miss-") as tmp_dir:
            tmp_root = Path(tmp_dir)
            _, c03_dir, ref_manifest = self._build_fixture(tmp_root)
            missing_cache = c03_dir / "references" / "Kmer-MultinomialNB_k4.pkl"
            proc = subprocess.run(
                [
                    sys.executable, str(RUNNER),
                    "--method", "Kmer-MultinomialNB",
                    "--queries", str(c03_dir / "queries_noise_00.csv"),
                    "--query-manifest", str(c03_dir / "query_manifest_noise_00.json"),
                    "--reference-manifest", str(ref_manifest),
                    "--output-dir", str(c03_dir / "comparison_results"),
                    "--k", "4", "--alpha", "1.0", "--num-classes", "5",
                    "--model-cache", str(missing_cache),
                    "--cache-only",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("--cache-only", proc.stderr)

    def test_complete_from_cache_resumes_running_and_skips_complete(self):
        """complete_c03_kmer_from_cache skips COMPLETE noise_00, resumes RUNNING noise_02, and runs remaining without train_csv."""
        with tempfile.TemporaryDirectory(prefix="c03-kmer-resume-") as tmp_dir:
            tmp_root = Path(tmp_dir)
            train_csv, c03_dir, ref_manifest = self._build_fixture(tmp_root)
            out_dir = c03_dir / "comparison_results"
            cache_pkl = c03_dir / "references" / "Kmer-MultinomialNB_k4.pkl"

            # 1. Initial fit + noise_00 prediction creates cache_pkl
            proc0 = subprocess.run(
                [
                    sys.executable, str(RUNNER),
                    "--method", "Kmer-MultinomialNB",
                    "--train-reference", str(train_csv),
                    "--queries", str(c03_dir / "queries_noise_00.csv"),
                    "--query-manifest", str(c03_dir / "query_manifest_noise_00.json"),
                    "--reference-manifest", str(ref_manifest),
                    "--output-dir", str(out_dir),
                    "--k", "4", "--alpha", "1.0", "--num-classes", "5",
                    "--model-cache", str(cache_pkl),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc0.returncode, 0, proc0.stderr)
            self.assertTrue(cache_pkl.is_file())
            # Delete train_csv to prove zero retraining occurs next
            train_csv.unlink()

            # 2. Simulate interrupted noise_02 manifest stuck in RUNNING
            man02 = out_dir / "manifest_Kmer-MultinomialNB_noise_02.json"
            man02.write_text(json.dumps({"completion": "RUNNING", "output_path": None}), encoding="utf-8")

            # 3. Run completion script for 00, 02, 05
            proc1 = subprocess.run(
                [
                    sys.executable, str(COMPLETER),
                    "--c03-dir", str(c03_dir),
                    "--method", "Kmer-MultinomialNB",
                    "--k", "4", "--alpha", "1.0", "--num-classes", "5",
                    "--noise-tags", "00", "02", "05",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc1.returncode, 0, proc1.stderr + proc1.stdout)
            self.assertIn("[SKIP] noise_00 already COMPLETE", proc1.stdout)

            for tag in ("00", "02", "05"):
                pred = out_dir / f"predictions_Kmer-MultinomialNB_noise_{tag}.csv"
                man = out_dir / f"manifest_Kmer-MultinomialNB_noise_{tag}.json"
                self.assertTrue(pred.is_file())
                meta = json.loads(man.read_text(encoding="utf-8"))
                self.assertEqual(meta["completion"], "COMPLETE")
                if tag in ("02", "05"):
                    self.assertTrue(meta["execution_details"]["cache_only"])
                    self.assertEqual(meta["execution_details"]["model_cache_sha256"], sha256_file(cache_pkl))


if __name__ == "__main__":
    unittest.main()
