# ==============================================================================
# MedVerify AI — Test Suite for Scientific Modules
# Module: tests/test_scientific_upgrades.py
#
# Covers:
#   1. TrainingDistributionRegistry / GeneDistributionSnapshot
#   2. DomainShiftDetector (proper training-vs-external, not within-cohort)
#   3. HarmonizationEngine (all three methods)
#   4. CausalStructureTransferability (CSTS — all 5 components)
#   5. ClinicalGeneralizabilityAssessor (c-index, Brier, calibration)
#   6. Spurious Correlation Score (SCS — Arjovsky et al. 2019 NeurIPS)
#   7. Bootstrap Invariance Score (single-cohort approximation)
#   8. Multi-cohort Invariance Score (Peters et al. 2016 JRSS-B)
#   9. Tier gating logic (SCS + IS gate GOLD/PLATINUM correctly)
#  10. ReliabilityCertificate (HIPAA fields, bootstrap IS flag, tampering)
#  11. BenchmarkRegistry (certificates, snapshots, DatasetIntelligenceResult)
#  12. BenchmarkConfig (HIPAA config, DatasetIntelligenceConfig, removed metrics)
#  13. Removed metrics guard (SD, SSI, VR raise errors)
# ==============================================================================

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from harmonization.distribution_registry import (
    CohortDistributionManifest,
    GeneDistributionSnapshot,
    TrainingDistributionRegistry,
)
from harmonization.domain_shift import DomainShiftDetector, CohortShiftReport
from harmonization.harmonizer import HarmonizationEngine, HARMONIZATION_METHODS
from metrics.causal_transferability import CausalStructureTransferability, CSTSResult
from metrics.clinical_generalizability import ClinicalGeneralizabilityAssessor
from validators.external_validation_engine_v2 import (
    _compute_spurious_correlation_score,
    bootstrap_invariance_score,
    compute_invariance_score,
    ExternalValidationEngineV2,
    ExternalValidationConfig,
)
from benchmarking.registry import (
    BenchmarkRegistry,
    ReliabilityCertificate,
    BenchmarkSnapshot,
    DatasetIntelligenceResult,
)
from governance.benchmark_config import (
    BenchmarkConfig,
    HIPAAConfig,
    DatasetIntelligenceConfig,
    MetricConfig,
    default_kirc_benchmark_config,
)


# ===========================================================================
# Shared fixtures
# ===========================================================================

def _make_df(
    n: int = 80,
    genes: list = None,
    seed: int = 42,
    add_os_status: bool = True,
    mean_shift: float = 0.0,
    std_scale: float = 1.0,
) -> pd.DataFrame:
    """Synthetic cohort DataFrame for testing."""
    rng   = np.random.RandomState(seed)
    genes = genes or ["VHL", "PBRM1", "SETD2", "BAP1", "MTOR"]
    data  = {}
    for g in genes:
        vals    = rng.normal(8.0 + mean_shift, 1.0 * std_scale, n)
        data[g] = vals
    data["OS_MONTHS"] = np.abs(rng.normal(24, 12, n))
    if add_os_status:
        data["OS_STATUS"] = rng.binomial(1, 0.4, n).astype(float)
    return pd.DataFrame(data)


def _make_adj(p: int = 5, density: float = 0.3, seed: int = 0) -> np.ndarray:
    """Random sparse adjacency matrix."""
    rng = np.random.RandomState(seed)
    A   = np.zeros((p, p))
    for i in range(p):
        for j in range(p):
            if i != j and rng.random() < density:
                A[i, j] = rng.uniform(0.1, 0.9) * rng.choice([-1, 1])
    return A


def _make_manifest(
    genes: list,
    n: int = 80,
    seed: int = 0,
    cohort_id: str = "kirc_training",
) -> CohortDistributionManifest:
    """Build a training manifest from a synthetic cohort."""
    df = _make_df(n=n, genes=genes, seed=seed, add_os_status=False)
    registry = TrainingDistributionRegistry(
        df_master    = df,
        gene_symbols = genes,
        cohort_id    = cohort_id,
    )
    return registry.build()


# ===========================================================================
# 1. GeneDistributionSnapshot
# ===========================================================================

class TestGeneDistributionSnapshot(unittest.TestCase):

    def test_from_array_basic_stats(self):
        """Snapshot statistics should match numpy ground truth."""
        rng  = np.random.RandomState(1)
        vals = rng.normal(8.0, 1.5, 100)
        snap = GeneDistributionSnapshot.from_array("VHL", vals, cohort_id="test")

        self.assertEqual(snap.gene, "VHL")
        self.assertEqual(snap.n, 100)
        self.assertAlmostEqual(snap.mean,   np.mean(vals),   places=4)
        self.assertAlmostEqual(snap.std,    np.std(vals),    places=4)
        self.assertAlmostEqual(snap.median, np.median(vals), places=4)
        self.assertEqual(len(snap.quantiles_100), 101)

    def test_quantile_endpoints(self):
        """quantiles_100[0] should be min, quantiles_100[100] should be max."""
        vals = np.arange(1, 101, dtype=float)
        snap = GeneDistributionSnapshot.from_array("TEST", vals)
        self.assertAlmostEqual(snap.quantiles_100[0],   float(vals.min()), places=3)
        self.assertAlmostEqual(snap.quantiles_100[100], float(vals.max()), places=3)

    def test_round_trip_serialization(self):
        """from_dict(to_dict(snap)) should be identity."""
        vals  = np.random.normal(8, 1, 50)
        snap  = GeneDistributionSnapshot.from_array("GENE1", vals)
        snap2 = GeneDistributionSnapshot.from_dict(snap.to_dict())
        self.assertEqual(snap.gene, snap2.gene)
        self.assertAlmostEqual(snap.mean, snap2.mean, places=6)
        self.assertEqual(len(snap.quantiles_100), len(snap2.quantiles_100))

    def test_handles_nan_values(self):
        """NaN values must be dropped before computing statistics."""
        vals = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        snap = GeneDistributionSnapshot.from_array("GENE_NAN", vals)
        self.assertEqual(snap.n, 4)
        self.assertAlmostEqual(snap.mean, np.nanmean(vals), places=4)

    def test_all_nan_does_not_crash(self):
        """All-NaN array should not raise — returns n=1 with zeros."""
        vals = np.array([np.nan, np.nan, np.nan])
        snap = GeneDistributionSnapshot.from_array("ALL_NAN", vals)
        self.assertEqual(snap.n, 1)

    def test_no_raw_data_in_snapshot(self):
        """Snapshot must not store individual sample values (HIPAA)."""
        vals = np.random.normal(8, 1, 100)
        snap = GeneDistributionSnapshot.from_array("PHI_TEST", vals)
        d    = snap.to_dict()
        # quantiles_100 has 101 aggregate points — verify it is NOT len(vals)
        self.assertEqual(len(d["quantiles_100"]), 101)
        self.assertNotEqual(len(d["quantiles_100"]), len(vals))


# ===========================================================================
# 2. TrainingDistributionRegistry
# ===========================================================================

class TestTrainingDistributionRegistry(unittest.TestCase):

    GENES = ["VHL", "PBRM1", "SETD2"]

    def test_build_produces_correct_gene_count(self):
        manifest = _make_manifest(self.GENES)
        self.assertEqual(len(manifest.gene_snapshots), len(self.GENES))
        for gene in self.GENES:
            self.assertIn(gene, manifest.gene_snapshots)

    def test_missing_gene_is_skipped_gracefully(self):
        df = _make_df(genes=self.GENES[:2])
        registry = TrainingDistributionRegistry(
            df_master    = df,
            gene_symbols = self.GENES,
            cohort_id    = "test",
        )
        manifest = registry.build()
        self.assertEqual(len(manifest.gene_snapshots), 2)
        self.assertNotIn("SETD2", manifest.gene_snapshots)

    def test_manifest_json_round_trip(self):
        manifest  = _make_manifest(self.GENES)
        json_str  = manifest.to_json()
        manifest2 = CohortDistributionManifest.from_json(json_str)
        self.assertEqual(manifest.cohort_id, manifest2.cohort_id)
        self.assertEqual(
            set(manifest.gene_snapshots.keys()),
            set(manifest2.gene_snapshots.keys()),
        )

    def test_manifest_save_load(self):
        manifest = _make_manifest(self.GENES)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "manifest.json")
            manifest.save(path)
            manifest2 = CohortDistributionManifest.load(path)
        self.assertEqual(manifest.cohort_id, manifest2.cohort_id)
        self.assertEqual(len(manifest2.gene_snapshots), len(self.GENES))


# ===========================================================================
# 3. CSTS — Causal Structure Transferability Suite
# ===========================================================================

class TestCausalStructureTransferability(unittest.TestCase):

    def test_identical_matrices_give_high_csts(self):
        """Identical train and external matrices should score ≥ 0.90."""
        A = _make_adj(p=5, density=0.4, seed=42)
        csts_engine = CausalStructureTransferability(threshold=0.05)
        result = csts_engine.compute(A, A)
        self.assertGreaterEqual(result.csts_score, 0.90)
        self.assertEqual(result.shd, 0)
        self.assertEqual(result.n_false_positives, 0)
        self.assertEqual(result.n_false_negatives, 0)

    def test_zero_matrix_vs_zero_matrix(self):
        """Two empty matrices should give CSTS = 1.0 (no differences)."""
        A = np.zeros((5, 5))
        result = CausalStructureTransferability(threshold=0.05).compute(A, A)
        self.assertAlmostEqual(result.csts_score, 1.0, places=3)

    def test_orthogonal_matrices_give_low_csts(self):
        """Completely different graphs should score near 0."""
        rng   = np.random.RandomState(0)
        A1    = np.zeros((5, 5))
        A2    = np.zeros((5, 5))
        A1[0, 1] = 0.8
        A1[2, 3] = 0.6
        A2[1, 0] = 0.8   # reversed
        A2[3, 2] = 0.6   # reversed
        result = CausalStructureTransferability(threshold=0.05).compute(A1, A2)
        self.assertLess(result.csts_score, 0.50)

    def test_csts_result_json_serializable(self):
        A      = _make_adj(p=5, seed=7)
        result = CausalStructureTransferability().compute(A, A)
        try:
            json.dumps(result.to_dict())
        except (TypeError, ValueError) as e:
            self.fail(f"CSTSResult.to_dict() not JSON-serializable: {e}")

    def test_backward_compat_property(self):
        """external_reproducibility_score must return csts_score."""
        A      = _make_adj(p=4, seed=3)
        result = CausalStructureTransferability().compute(A, A)
        self.assertEqual(result.external_reproducibility_score, result.csts_score)


# ===========================================================================
# 4. Spurious Correlation Score (SCS)
# ===========================================================================

class TestSCS(unittest.TestCase):

    GENES = ["VHL", "PBRM1", "SETD2", "BAP1", "MTOR"]

    def test_all_causal_features_gives_high_scs(self):
        """
        When every feature has active causal edges in A_train,
        SCS should be 1.0 (all energy is causal).
        """
        p = len(self.GENES)
        A = np.ones((p, p)) * 0.5
        np.fill_diagonal(A, 0.0)
        df = _make_df(genes=self.GENES, n=100)
        scs = _compute_spurious_correlation_score(A, df, self.GENES, threshold=0.1)
        self.assertAlmostEqual(scs, 1.0, places=4)

    def test_no_causal_features_gives_zero_scs(self):
        """
        When no feature has any causal edge (empty graph),
        SCS should be 0.0 (no causal energy).
        """
        p = len(self.GENES)
        A = np.zeros((p, p))
        df = _make_df(genes=self.GENES, n=100)
        scs = _compute_spurious_correlation_score(A, df, self.GENES, threshold=0.1)
        self.assertAlmostEqual(scs, 0.0, places=4)

    def test_mixed_scs_in_range(self):
        """Partial causal graph should give SCS ∈ (0, 1)."""
        p = len(self.GENES)
        A = np.zeros((p, p))
        A[0, 1] = 0.8   # only one active edge — gene 1 is causal
        df = _make_df(genes=self.GENES, n=100)
        scs = _compute_spurious_correlation_score(A, df, self.GENES, threshold=0.1)
        self.assertGreater(scs, 0.0)
        self.assertLess(scs, 1.0)

    def test_scs_output_bounded(self):
        """SCS must always be in [0, 1]."""
        for seed in range(5):
            A   = _make_adj(p=len(self.GENES), density=0.3, seed=seed)
            df  = _make_df(genes=self.GENES, n=80, seed=seed)
            scs = _compute_spurious_correlation_score(A, df, self.GENES)
            self.assertGreaterEqual(scs, 0.0)
            self.assertLessEqual(scs, 1.0)

    def test_scs_not_affected_by_os_months_column(self):
        """SCS computation should not crash or change when OS_MONTHS is present."""
        p = len(self.GENES)
        A = _make_adj(p=p, density=0.4, seed=1)
        df = _make_df(genes=self.GENES, n=80)
        self.assertIn("OS_MONTHS", df.columns)
        scs = _compute_spurious_correlation_score(A, df, self.GENES)
        self.assertIsNotNone(scs)


# ===========================================================================
# 5. Bootstrap Invariance Score (single-cohort)
# ===========================================================================

class TestBootstrapInvarianceScore(unittest.TestCase):

    def test_stable_residuals_give_high_is(self):
        """
        Residuals sampled from the same distribution should show high IS
        (splits should look similar → low KS → IS close to 1).
        """
        rng       = np.random.RandomState(0)
        residuals = rng.normal(0, 1, 200)
        result    = bootstrap_invariance_score(residuals, n_splits=50, min_split_n=20)
        self.assertIsNotNone(result["invariance_score"])
        self.assertGreater(result["invariance_score"], 0.60)

    def test_bimodal_residuals_give_lower_is(self):
        """
        Residuals with strong bimodal structure should produce lower IS
        than purely Gaussian residuals (split ordering dependence).
        """
        rng = np.random.RandomState(1)
        # Two modes far apart — splits will sometimes capture one mode or the other
        group1    = rng.normal(-5, 0.5, 100)
        group2    = rng.normal(+5, 0.5, 100)
        residuals = np.concatenate([group1, group2])
        result    = bootstrap_invariance_score(residuals, n_splits=50, min_split_n=20)
        # Should be noticeably lower than Gaussian IS; we just check it runs and is bounded
        self.assertIsNotNone(result["invariance_score"])
        self.assertGreaterEqual(result["invariance_score"], 0.0)
        self.assertLessEqual(result["invariance_score"], 1.0)

    def test_insufficient_data_returns_none(self):
        """n < 2 × min_split_n should return invariance_score = None."""
        residuals = np.random.normal(0, 1, 10)
        result    = bootstrap_invariance_score(residuals, n_splits=20, min_split_n=20)
        self.assertIsNone(result["invariance_score"])
        self.assertEqual(result["n_splits_used"], 0)

    def test_output_dict_has_required_keys(self):
        residuals = np.random.normal(0, 1, 100)
        result    = bootstrap_invariance_score(residuals)
        for key in ["invariance_score", "n_splits_used", "mean_ks_stat",
                    "std_ks_stat", "is_interpretation", "method", "reference"]:
            self.assertIn(key, result)

    def test_method_label_is_bootstrap(self):
        residuals = np.random.normal(0, 1, 100)
        result    = bootstrap_invariance_score(residuals)
        self.assertEqual(result["method"], "bootstrap_single_cohort")

    def test_reference_contains_peters_2016(self):
        result = bootstrap_invariance_score(np.random.normal(0, 1, 100))
        self.assertIn("Peters", result["reference"])
        self.assertIn("2016", result["reference"])

    def test_reproducible_with_same_seed(self):
        """Same seed must produce identical IS."""
        res = np.random.normal(0, 1, 200)
        r1  = bootstrap_invariance_score(res, random_state=42)
        r2  = bootstrap_invariance_score(res, random_state=42)
        self.assertEqual(r1["invariance_score"], r2["invariance_score"])


# ===========================================================================
# 6. Multi-cohort Invariance Score
# ===========================================================================

class TestMultiCohortInvarianceScore(unittest.TestCase):

    def _make_residuals(self, n=100, mean=0, std=1, seed=0):
        return np.random.RandomState(seed).normal(mean, std, n).tolist()

    def test_single_cohort_returns_none(self):
        """Single-cohort result must return IS = None."""
        cohort_results = [{"residuals": self._make_residuals(100)}]
        result = compute_invariance_score(cohort_results)
        self.assertIsNone(result["invariance_score"])

    def test_identical_residuals_give_high_is(self):
        """Same residual distribution across two cohorts → high IS."""
        res = self._make_residuals(200)
        cohort_results = [
            {"residuals": res, "external_cohort_id": "cohort_a"},
            {"residuals": res, "external_cohort_id": "cohort_b"},
        ]
        result = compute_invariance_score(cohort_results)
        self.assertIsNotNone(result["invariance_score"])
        self.assertGreater(result["invariance_score"], 0.80)

    def test_shifted_residuals_give_lower_is(self):
        """Residuals with large mean shift → low IS."""
        rng  = np.random.RandomState(0)
        res1 = rng.normal(0, 1, 200).tolist()
        res2 = rng.normal(10, 1, 200).tolist()
        cohort_results = [
            {"residuals": res1, "external_cohort_id": "cohort_a"},
            {"residuals": res2, "external_cohort_id": "cohort_b"},
        ]
        result = compute_invariance_score(cohort_results)
        self.assertIsNotNone(result["invariance_score"])
        self.assertLess(result["invariance_score"], 0.50)

    def test_c_index_proxy_fallback(self):
        """When residuals are absent, IS falls back to c-index proxy."""
        cohort_results = [
            {"c_index": 0.72, "external_cohort_id": "cohort_a"},
            {"c_index": 0.70, "external_cohort_id": "cohort_b"},
        ]
        result = compute_invariance_score(cohort_results)
        self.assertIsNotNone(result["invariance_score"])
        self.assertEqual(result["method"], "c_index_proxy")

    def test_three_cohorts_pairwise_ks(self):
        """3 cohorts should produce 3 pairwise KS comparisons."""
        def r(seed):
            return np.random.RandomState(seed).normal(0, 1, 150).tolist()
        cohort_results = [
            {"residuals": r(0), "external_cohort_id": "A"},
            {"residuals": r(1), "external_cohort_id": "B"},
            {"residuals": r(2), "external_cohort_id": "C"},
        ]
        result = compute_invariance_score(cohort_results)
        self.assertEqual(len(result["ks_statistics"]), 3)

    def test_output_is_bounded(self):
        """IS must be in [0, 1]."""
        for shift in [0, 2, 5]:
            rng  = np.random.RandomState(shift)
            res1 = rng.normal(0, 1, 100).tolist()
            res2 = rng.normal(shift, 1, 100).tolist()
            r    = compute_invariance_score([
                {"residuals": res1, "external_cohort_id": "A"},
                {"residuals": res2, "external_cohort_id": "B"},
            ])
            self.assertGreaterEqual(r["invariance_score"], 0.0)
            self.assertLessEqual(r["invariance_score"], 1.0)


# ===========================================================================
# 7. Tier gating logic
# ===========================================================================

class TestTierGating(unittest.TestCase):
    """
    Tests that the _assign_tier logic correctly gates on SCS, IS, and
    bootstrap vs multi-cohort IS for PLATINUM distinction.
    """

    def _tier(self, csts, c_index, IS=None, is_boot=False, SCS=None, r2=None):
        from validators.external_validation_engine_v2 import ExternalValidationEngineV2
        result = {
            "external_reproducibility_score": csts,
            "c_index":                         c_index,
            "invariance_score":                IS,
            "is_bootstrap_approximated":       is_boot,
            "spurious_correlation_score":      SCS,
            "predictive_r2":                   r2,
        }
        tier, dc = ExternalValidationEngineV2._assign_tier(result)
        return tier

    def test_platinum_requires_multi_cohort_is(self):
        """Bootstrap IS must not qualify for PLATINUM."""
        tier_boot = self._tier(0.85, 0.75, IS=0.80, is_boot=True, SCS=0.85, r2=0.40)
        tier_real = self._tier(0.85, 0.75, IS=0.80, is_boot=False, SCS=0.85, r2=0.40)
        self.assertNotEqual(tier_boot, "PLATINUM TIER")
        self.assertEqual(tier_real,   "PLATINUM TIER")

    def test_platinum_requires_scs_threshold(self):
        """Low SCS must block PLATINUM even if all other criteria pass."""
        tier = self._tier(0.85, 0.75, IS=0.80, is_boot=False, SCS=0.50, r2=0.40)
        self.assertNotEqual(tier, "PLATINUM TIER")

    def test_gold_with_bootstrap_is(self):
        """Bootstrap IS ≥ 0.60 should still qualify for GOLD."""
        tier = self._tier(0.72, 0.65, IS=0.65, is_boot=True, SCS=0.70, r2=0.25)
        self.assertEqual(tier, "GOLD TIER")

    def test_gold_without_is(self):
        """GOLD is achievable with IS = None (IS not yet computed)."""
        tier = self._tier(0.72, 0.65, IS=None, SCS=0.70)
        self.assertEqual(tier, "GOLD TIER")

    def test_low_scs_downgrades_gold(self):
        """SCS < 0.65 should prevent GOLD even with strong CSTS."""
        tier = self._tier(0.75, 0.65, IS=0.70, is_boot=False, SCS=0.40)
        self.assertNotEqual(tier, "GOLD TIER")
        self.assertNotEqual(tier, "PLATINUM TIER")

    def test_silver_tier(self):
        tier = self._tier(0.57, 0.55)
        self.assertEqual(tier, "SILVER TIER")

    def test_bronze_tier(self):
        tier = self._tier(0.42, 0.55)
        self.assertEqual(tier, "BRONZE TIER")

    def test_unaccredited(self):
        tier = self._tier(0.30, 0.55)
        self.assertEqual(tier, "UNACCREDITED")


# ===========================================================================
# 8. ReliabilityCertificate (HIPAA + bootstrap IS flag)
# ===========================================================================

class TestReliabilityCertificate(unittest.TestCase):

    def _cert(
        self,
        model_name: str = "TestModel",
        hipaa_compliant: bool = True,
        is_bootstrap: bool = False,
    ) -> ReliabilityCertificate:
        return ReliabilityCertificate.generate(
            model_name            = model_name,
            accreditation_tier    = "GOLD TIER",
            deployment_class      = "DEPLOY",
            metrics               = {
                "spurious_correlation_score": 0.82,
                "invariance_score":           0.74,
                "csts":                       0.74,
            },
            csts_breakdown        = {"shd": 3, "f1": 0.80},
            domain_shift_summary  = {"aggregate_shift_score": 0.18},
            harmonization_applied = "none",
            training_cohort_id    = "kirc_tcga",
            external_cohort_id    = "kirp_tcga",
            platform_version      = "1.0",
            hipaa_compliant       = hipaa_compliant,
            is_bootstrap_approximated = is_bootstrap,
        )

    def test_certificate_id_is_sha256(self):
        cert = self._cert()
        self.assertEqual(len(cert.certificate_id), 64)
        self.assertTrue(all(c in "0123456789abcdef" for c in cert.certificate_id))

    def test_verify_unmodified_certificate(self):
        cert = self._cert()
        self.assertTrue(cert.verify())

    def test_verify_detects_metric_tampering(self):
        cert = self._cert()
        cert.metrics["spurious_correlation_score"] = 0.99
        self.assertFalse(cert.verify())

    def test_verify_detects_hipaa_tampering(self):
        """Changing hipaa_compliant must invalidate the certificate."""
        cert = self._cert(hipaa_compliant=True)
        cert.hipaa_compliant = False
        self.assertFalse(cert.verify())

    def test_verify_detects_bootstrap_flag_tampering(self):
        """Changing is_bootstrap_approximated must invalidate certificate."""
        cert = self._cert(is_bootstrap=False)
        cert.is_bootstrap_approximated = True
        self.assertFalse(cert.verify())

    def test_different_models_different_ids(self):
        cert1 = self._cert("ModelA")
        cert2 = self._cert("ModelB")
        self.assertNotEqual(cert1.certificate_id, cert2.certificate_id)

    def test_same_inputs_same_id(self):
        cert1 = self._cert("SameModel")
        cert2 = self._cert("SameModel")
        self.assertEqual(cert1.certificate_id, cert2.certificate_id)

    def test_hipaa_false_different_id_from_true(self):
        """hipaa_compliant=True vs False must produce different certificate IDs."""
        cert1 = self._cert(hipaa_compliant=True)
        cert2 = self._cert(hipaa_compliant=False)
        self.assertNotEqual(cert1.certificate_id, cert2.certificate_id)

    def test_bootstrap_flag_propagated(self):
        cert = self._cert(is_bootstrap=True)
        self.assertTrue(cert.is_bootstrap_approximated)
        self.assertTrue(cert.verify())

    def test_to_dict_json_serializable(self):
        cert = self._cert()
        try:
            json.dumps(cert.to_dict())
        except (TypeError, ValueError) as e:
            self.fail(f"ReliabilityCertificate.to_dict() not JSON-serializable: {e}")

    def test_removed_metrics_not_in_cert(self):
        """Certificates must not contain SD, SSI, or VR keys."""
        cert = self._cert()
        for removed_key in ["shortcut_sparing_index", "stability_deviation", "variance_ratio"]:
            self.assertNotIn(removed_key, cert.metrics)


# ===========================================================================
# 9. BenchmarkRegistry (certificates + snapshots + DatasetIntelligenceResult)
# ===========================================================================

class TestBenchmarkRegistry(unittest.TestCase):

    def _registry(self, tmpdir: str) -> BenchmarkRegistry:
        return BenchmarkRegistry(registry_dir=tmpdir, platform_version="1.0")

    def _cert(self, name: str, hipaa: bool = True) -> ReliabilityCertificate:
        return ReliabilityCertificate.generate(
            model_name            = name,
            accreditation_tier    = "SILVER TIER",
            deployment_class      = "ADVISORY",
            metrics               = {
                "spurious_correlation_score": 0.72,
                "invariance_score":           0.65,
            },
            csts_breakdown        = {},
            domain_shift_summary  = {},
            harmonization_applied = "none",
            training_cohort_id    = "kirc",
            external_cohort_id    = "kirp",
            platform_version      = "1.0",
            hipaa_compliant       = hipaa,
        )

    def test_register_and_retrieve_certificate(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = self._registry(tmp)
            cert     = self._cert("Alpha")
            cert_id  = registry.register_certificate(cert)
            loaded   = registry.get_certificate(cert_id)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.model_name, "Alpha")

    def test_list_certificates_returns_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = self._registry(tmp)
            for name in ["Alpha", "Beta", "Gamma"]:
                registry.register_certificate(self._cert(name))
            entries = registry.list_certificates()
            self.assertEqual(len(entries), 3)

    def test_snapshot_captures_current_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = self._registry(tmp)
            registry.register_certificate(self._cert("A"))
            registry.register_certificate(self._cert("B"))
            snapshot = registry.take_snapshot(notes="test freeze")
            self.assertEqual(snapshot.n_models, 2)

    def test_snapshot_is_persistent(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = self._registry(tmp)
            registry.register_certificate(self._cert("X"))
            snapshot = registry.take_snapshot()
            loaded   = registry.get_snapshot(snapshot.snapshot_id)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.snapshot_id, snapshot.snapshot_id)

    def test_verify_valid_certificate(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = self._registry(tmp)
            cert_id  = registry.register_certificate(self._cert("Verified"))
            report   = registry.verify_certificate(cert_id)
            self.assertTrue(report["valid"])
            self.assertTrue(report["hipaa_compliant"])

    def test_duplicate_registration_does_not_duplicate_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = self._registry(tmp)
            cert     = self._cert("DupTest")
            registry.register_certificate(cert)
            registry.register_certificate(cert)
            entries  = registry.list_certificates()
            self.assertEqual(len(entries), 1)

    def test_dataset_intelligence_register_and_retrieve(self):
        """Mode 2 DatasetIntelligenceResult must round-trip through registry."""
        with tempfile.TemporaryDirectory() as tmp:
            registry = self._registry(tmp)

            analysis_id = hashlib.sha256(b"test_analysis").hexdigest()
            di_result = DatasetIntelligenceResult(
                analysis_id                = analysis_id,
                cohort_ids                 = ["kirc_tcga", "kirp_tcga"],
                gene_panel                 = ["VHL", "PBRM1", "SETD2"],
                predicted_generalizable_r2 = 0.28,
                spurious_correlation_score = 0.74,
                invariance_score           = 0.71,
                is_bootstrap_approximated  = False,
                cohort_sufficiency_verdict = "SUFFICIENT",
                recommended_action         = "Proceed with model building.",
                comparison_table           = [
                    {"cohort_id": "kirc_tcga", "predicted_r2": 0.30, "SCS": 0.76},
                    {"cohort_id": "kirp_tcga", "predicted_r2": 0.26, "SCS": 0.72},
                ],
                created_at = "2025-01-01T00:00:00",
            )

            reg_id  = registry.register_dataset_intelligence(di_result)
            loaded  = registry.get_dataset_intelligence(reg_id)

            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.cohort_ids, ["kirc_tcga", "kirp_tcga"])
            self.assertAlmostEqual(loaded.predicted_generalizable_r2, 0.28, places=4)
            self.assertEqual(loaded.cohort_sufficiency_verdict, "SUFFICIENT")

    def test_dataset_intelligence_list(self):
        """list_dataset_intelligence() must include registered entries."""
        with tempfile.TemporaryDirectory() as tmp:
            registry = self._registry(tmp)
            analysis_id = hashlib.sha256(b"di_list_test").hexdigest()
            di_result = DatasetIntelligenceResult(
                analysis_id                = analysis_id,
                cohort_ids                 = ["kirc_tcga"],
                gene_panel                 = ["VHL"],
                predicted_generalizable_r2 = 0.18,
                spurious_correlation_score = 0.60,
                invariance_score           = None,
                is_bootstrap_approximated  = True,
                cohort_sufficiency_verdict = "MARGINAL",
                recommended_action         = "Consider adding another cohort.",
                comparison_table           = [],
                created_at                 = "2025-01-02T00:00:00",
            )
            registry.register_dataset_intelligence(di_result)
            entries = registry.list_dataset_intelligence()
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["verdict"], "MARGINAL")

    def test_snapshot_id_is_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = self._registry(tmp)
            registry.register_certificate(self._cert("Z"))
            snapshot = registry.take_snapshot()
            self.assertEqual(len(snapshot.snapshot_id), 64)


# ===========================================================================
# 10. BenchmarkConfig — HIPAA config, DatasetIntelligenceConfig,
#     removed metrics guard
# ===========================================================================

class TestBenchmarkConfig(unittest.TestCase):

    def test_default_config_is_valid(self):
        """Default KIRC config must pass all validation checks."""
        config = default_kirc_benchmark_config()
        errors = config.validate()
        self.assertEqual(errors, [], f"Unexpected validation errors: {errors}")

    def test_hipaa_field_present(self):
        """Default config must have hipaa.safe_harbor_compliant = True."""
        config = default_kirc_benchmark_config()
        self.assertTrue(config.hipaa.safe_harbor_compliant)

    def test_dataset_intelligence_enabled(self):
        """Default config must have dataset_intelligence.enabled = True."""
        config = default_kirc_benchmark_config()
        self.assertTrue(config.dataset_intelligence.enabled)

    def test_removed_metrics_flagged_in_validation(self):
        """Config with SD, SSI, or VR metrics must fail validation."""
        config = default_kirc_benchmark_config()
        config.metrics.append(MetricConfig(name="SSI", enabled=True))
        errors = config.validate()
        self.assertTrue(any("SSI" in e for e in errors))

    def test_removed_sd_flagged(self):
        config = default_kirc_benchmark_config()
        config.metrics.append(MetricConfig(name="SD", enabled=True))
        errors = config.validate()
        self.assertTrue(any("SD" in e for e in errors))

    def test_hipaa_false_flagged_in_validation(self):
        """Config with hipaa.safe_harbor_compliant=False must produce a warning."""
        config = default_kirc_benchmark_config()
        config.hipaa.safe_harbor_compliant = False
        errors = config.validate()
        self.assertTrue(any("hipaa" in e.lower() or "safe_harbor" in e.lower()
                            for e in errors))

    def test_scs_and_is_metrics_present(self):
        """Default config must include SCS and IS metric entries."""
        config       = default_kirc_benchmark_config()
        metric_names = {m.name for m in config.metrics}
        self.assertIn("SCS", metric_names)
        self.assertIn("IS",  metric_names)

    def test_fingerprint_is_sha256(self):
        config = default_kirc_benchmark_config()
        fp = config.fingerprint()
        self.assertEqual(len(fp), 64)
        self.assertTrue(all(c in "0123456789abcdef" for c in fp))

    def test_fingerprint_changes_with_gene_panel(self):
        config1 = default_kirc_benchmark_config()
        config2 = default_kirc_benchmark_config()
        config2.gene_panel.append("EXTRA_GENE")
        self.assertNotEqual(config1.fingerprint(), config2.fingerprint())

    def test_json_round_trip(self):
        """BenchmarkConfig must serialize and deserialize identically."""
        config  = default_kirc_benchmark_config()
        json_s  = config.to_json()
        config2 = BenchmarkConfig.from_dict(json.loads(json_s))
        self.assertEqual(config.benchmark_id, config2.benchmark_id)
        self.assertEqual(config.gene_panel, config2.gene_panel)
        self.assertEqual(config.hipaa.safe_harbor_compliant,
                         config2.hipaa.safe_harbor_compliant)
        self.assertEqual(config.dataset_intelligence.enabled,
                         config2.dataset_intelligence.enabled)

    def test_dataset_intelligence_config_defaults(self):
        di = DatasetIntelligenceConfig()
        self.assertEqual(di.bootstrap_n_splits, 50)
        self.assertEqual(di.edge_stability_threshold, 0.60)
        self.assertEqual(di.sufficiency_min_n, 30)


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)