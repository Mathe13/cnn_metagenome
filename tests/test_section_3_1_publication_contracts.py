"""Contract tests for Section 3.1 publication pipeline fixes (T1, T2, manuscript)."""

import unittest
from pathlib import Path

import pandas as pd

from viral_cnn.reporting.manuscript import generate_manuscript_content
from viral_cnn.reporting.publication import (
    PublicationValidationError,
    load_publication_config,
    validate_selection,
)
from viral_cnn.reporting.tables import generate_table_2_profiling
from viral_cnn.reporting.transformations import (
    transform_table_1_metrics,
    transform_table_2_profiling,
)


class TestSection31PublicationContracts(unittest.TestCase):
    """Verify Section 3.1 publication schema, no-fallback VRAM, and manuscript accuracy."""

    def test_t2_rejects_missing_peak_vram_even_when_size_mb_present(self):
        """T2 must raise PublicationValidationError instead of substituting size_mb for peak_vram_mb."""
        df_no_vram = pd.DataFrame({
            "model_name": ["resnet_clean_species"],
            "backbone_params": [15955584],
            "head_params": [28036467],
            "total_params": [43992051],
            "size_mb": [168.02],
            "gflops": [0.3519],
            "avg_latency_ms": [5.09],
            "throughput_seq_sec": [6291.7],
        })
        with self.assertRaises(PublicationValidationError) as ctx:
            transform_table_2_profiling(df_no_vram, {})
        self.assertIn("peak_vram_mb", str(ctx.exception))

    def test_t2_excludes_heuristic_gflops_and_preserves_empirical_vram(self):
        """T2 transforms canonical 01b profiling, retains empirical peak_vram_mb, and omits gflops."""
        t2_path = Path("results_reproduction/runs/m02-prof-27d58e4c4dfb/short/01b/table2_profiling.csv")
        df_raw = pd.read_csv(t2_path)
        df_out = transform_table_2_profiling(df_raw, {})
        self.assertEqual(len(df_out), 7)
        self.assertIn("peak_vram_mb", df_out.columns)
        self.assertIn("device_name", df_out.columns)
        self.assertIn("precision", df_out.columns)
        self.assertIn("pytorch_version", df_out.columns)
        self.assertNotIn("gflops", df_out.columns)
        r50 = df_out[df_out["model"] == "resnet_clean_species"].iloc[0]
        self.assertAlmostEqual(float(r50["peak_vram_mb"]), 194.30, places=2)
        self.assertNotAlmostEqual(float(r50["peak_vram_mb"]), 168.02, places=2)

    def test_t1_preserves_macro_f1_weighted_f1_and_bootstrap_cis(self):
        """T1 transforms canonical M02 summary and preserves weighted_f1, n_samples, and 95% CIs."""
        t1_path = Path("results_reproduction/runs/m02-97c51b52e5344e58/short/01/benchmark_clean_noise_summary.csv")
        df_raw = pd.read_csv(t1_path)
        df_out = transform_table_1_metrics(df_raw, {})
        self.assertEqual(len(df_out), 7)
        for col in (
            "model",
            "taxonomic_level",
            "n_samples",
            "accuracy",
            "top_5",
            "macro_f1",
            "weighted_f1",
            "accuracy_ci_lower",
            "accuracy_ci_upper",
            "top_5_ci_lower",
            "top_5_ci_upper",
            "macro_f1_ci_lower",
            "macro_f1_ci_upper",
            "weighted_f1_ci_lower",
            "weighted_f1_ci_upper",
        ):
            self.assertIn(col, df_out.columns, f"Missing expected T1 column: {col}")
        r50 = df_out[df_out["model"] == "resnet_clean_species"].iloc[0]
        self.assertAlmostEqual(float(r50["accuracy"]), 84.8916, places=4)
        self.assertAlmostEqual(float(r50["weighted_f1"]), 0.845885, places=5)
        self.assertGreater(float(r50["accuracy_ci_upper"]), float(r50["accuracy_ci_lower"]))

    def test_publication_c06_validates_t1_and_t2_01b(self):
        """configs/publication_c06.yaml validates T1 (EMPIRICAL_VERIFIED) and T2 01b (DERIVED_VERIFIED)."""
        cfg = load_publication_config(Path("configs/publication_c06.yaml"))
        rows = validate_selection(cfg, strict_empirical=False)
        by_id = {r["item_id"]: r for r in rows}
        self.assertEqual(by_id["T1"]["status"], "EMPIRICAL_VERIFIED", by_id["T1"].get("diagnostic"))
        self.assertEqual(by_id["T2"]["status"], "DERIVED_VERIFIED", by_id["T2"].get("diagnostic"))
        self.assertIn("short/01b/table2_profiling.csv", by_id["T2"]["artifact"])

    def test_manuscript_and_table2_remove_gflops_and_outdated_section_3_1_values(self):
        """manuscript.py and tables.py reflect audited Section 3.1 values and omit GFLOPs from Table 2."""
        df_t2 = generate_table_2_profiling()
        self.assertNotIn("gflops", df_t2.columns)
        self.assertIn("peak_vram_mb", df_t2.columns)

        tex = generate_manuscript_content(review_mode=False)
        self.assertNotIn(r"\textbf{GFLOPs}", tex)
        self.assertNotIn("80.12 & 94.30", tex)
        self.assertNotIn("84.88 & 96.65", tex)
        self.assertIn("84.89 [84.85, 84.94]", tex)
        self.assertIn("32.86 [32.82, 32.91]", tex)
        self.assertIn("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", tex)
        self.assertIn("674.92", tex)


if __name__ == "__main__":
    unittest.main()
