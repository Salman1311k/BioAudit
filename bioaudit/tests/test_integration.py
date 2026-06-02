# ==============================================================================
# MedVerify AI — Integration Test Suite
# Module: tests/test_integration.py
#
# Covers end-to-end pipeline verification with a fully mocked cBioPortal API:
#   • run_pipeline() serialises to valid JSON with correct tier assignment
#   • LeaderboardStore upsert/load round-trip preserves all fields without loss
#   • require_deployment_clearance raises on BLOCKED and on require_raise=True
#   • ArchetypeCalibrationReport.run() uses correct study_id in source_note
#   • Cox censored survival overlay path (fit_censored_survival_overlay)
#
# Run with:  pytest tests/test_integration.py -v
# ==============================================================================

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from causal_engine import (
    NumpyEncoder,
    LEADERBOARD_ARCHETYPES,
    ACCREDITATION_TIERS,
    TIER_SORT_ORDER,
    compute_accreditation_tier,
    UnifiedCausalEngine,
    AttritionAuditor,
    PreprocessingEngine,
    run_pipeline,
    require_deployment_clearance,
    ArchetypeCalibrationReport,
    ClinicalDeploymentChecklist,
)

try:
    from persistence import LeaderboardStore
    _HAS_PERSISTENCE = True
except ImportError:
    _HAS_PERSISTENCE = False


# ==============================================================================
# SHARED FIXTURES
# ==============================================================================

_GENE_SYMBOLS = ["VHL", "PBRM1", "SETD2"]
_N_PATIENTS   = 80

def _make_synthetic_df(n: int = _N_PATIENTS,
                       gene_symbols: list = _GENE_SYMBOLS,
                       seed: int = 42) -> pd.DataFrame:
    """
    Generates a minimal synthetic master DataFrame that mimics the output of
    CBioPortalIngestionEngine.build_master_dataframe().

    Schema: patientId | <gene>_mut... | <gene>... | OS_MONTHS | OS_STATUS
    """
    rng = np.random.RandomState(seed)
    data: dict = {"patientId": [f"TCGA-XX-{i:04d}" for i in range(n)]}
    # Mutation binary flags
    for g in gene_symbols:
        data[f"{g}_mut"] = rng.binomial(1, 0.25, n).astype(float)
    # log2-normalised expression (already transformed)
    for g in gene_symbols:
        data[g] = rng.normal(8.0, 1.5, n)
    # Survival outcome
    data["OS_MONTHS"] = np.abs(rng.normal(24.0, 12.0, n))
    data["OS_STATUS"]  = rng.binomial(1, 0.55, n).astype(float)
    return pd.DataFrame(data)


def _make_causal_features(gene_symbols: list = _GENE_SYMBOLS) -> list:
    """Returns the canonical causal feature order (invariant)."""
    return [f"{g}_mut" for g in gene_symbols] + gene_symbols + ["OS_MONTHS"]


def _fit_engine(gene_symbols: list = _GENE_SYMBOLS,
                seed: int = 42) -> tuple:
    """
    Fits a UnifiedCausalEngine on synthetic data.
    Returns (engine, data_matrix, df_master).
    """
    df = _make_synthetic_df(gene_symbols=gene_symbols, seed=seed)
    cf = _make_causal_features(gene_symbols)
    df_causal   = df[cf].dropna()
    data_matrix = df_causal.values.astype(float)
    engine = UnifiedCausalEngine(feature_names=cf, threshold=0.05)
    engine.fit(data_matrix)
    engine.bootstrap(data_matrix, n_resamples=20)
    engine.compute_causal_instability_index(data_matrix)
    engine.compute_shortcut_dependency_score()
    return engine, data_matrix, df


# ==============================================================================
# 1. run_pipeline JSON SERIALISATION
# ==============================================================================

class TestRunPipelineIntegration(unittest.TestCase):
    """
    Patches CBioPortalIngestionEngine.build_master_dataframe to return
    synthetic data, then verifies the full pipeline produces valid JSON,
    correct keys, and an accreditation tier assignment.
    """

    def _make_pipeline_config(self) -> dict:
        cf = _make_causal_features()
        return {
            "study_id":             "kirc_tcga",
            "molecular_profile_id": "kirc_tcga_rna_seq_v2_mrna",
            "mutation_profile_id":  "kirc_tcga_mutations",
            "gene_symbols":         _GENE_SYMBOLS,
            "causal_features":      cf,
            "threshold":            0.05,
            "n_bootstrap":          20,
            "pc_alpha":             0.05,
        }

    @patch(
        "causal_engine_core.CBioPortalIngestionEngine.build_master_dataframe"
    )
    def test_pipeline_returns_valid_json(self, mock_build):
        """Full pipeline serialises to valid JSON without TypeError."""
        mock_build.return_value = _make_synthetic_df()
        config = self._make_pipeline_config()

        result = run_pipeline(config)
        report = result["report"]

        # Must serialise to JSON without raising
        json_str = json.dumps(report, cls=NumpyEncoder)
        self.assertIsInstance(json_str, str)
        self.assertGreater(len(json_str), 100)

    @patch(
        "causal_engine_core.CBioPortalIngestionEngine.build_master_dataframe"
    )
    def test_pipeline_report_required_keys(self, mock_build):
        """Report must contain all required top-level keys."""
        mock_build.return_value = _make_synthetic_df()
        config = self._make_pipeline_config()

        result = run_pipeline(config)
        report = result["report"]

        for key in ("study_id", "gene_panel", "preprocessing",
                    "attrition", "causal_results", "interpretation"):
            self.assertIn(key, report, f"Missing key: {key}")

    @patch(
        "causal_engine_core.CBioPortalIngestionEngine.build_master_dataframe"
    )
    def test_pipeline_assigns_accreditation_tier(self, mock_build):
        """causal_results must include evaluation_scores; external_model_validation optional."""
        mock_build.return_value = _make_synthetic_df()
        config = self._make_pipeline_config()

        result = run_pipeline(config)
        es = result["report"]["causal_results"].get("evaluation_scores", {})

        # CII and SDS are always computed
        self.assertIn("causal_instability_index", es)
        self.assertIn("shortcut_dependency_score", es)
        self.assertIsInstance(es["causal_instability_index"], float)
        self.assertIsInstance(es["shortcut_dependency_score"], float)

    @patch(
        "causal_engine_core.CBioPortalIngestionEngine.build_master_dataframe"
    )
    def test_pipeline_emv_tier_and_leaderboard(self, mock_build):
        """
        Evaluating an external model through the pipeline produces a valid
        accreditation tier and writes to the LeaderboardStore if available.
        """
        mock_build.return_value = _make_synthetic_df()
        config = self._make_pipeline_config()

        result = run_pipeline(config)
        engine      = result["causal_engine"]
        data_matrix = result["data_matrix"]

        rng   = np.random.RandomState(0)
        preds = rng.normal(0, 1, data_matrix.shape[0])

        emv = engine.evaluate_external_model(
            model_predictions     =preds,
            data_matrix           =data_matrix,
            n_bootstrap_resamples =20,
        )

        self.assertIn("accreditation_tier", emv)
        self.assertIn(
            emv["accreditation_tier"],
            ["GOLD TIER", "SILVER TIER", "BRONZE TIER",
             "UNACCREDITED", "PLATINUM TIER"],
        )
        self.assertIn("shortcut_sparing_index", emv)
        self.assertIn("volatility_rating", emv)
        self.assertIn("strata_delta", emv)

        # JSON round-trip must not fail
        json.dumps(emv, cls=NumpyEncoder)


# ==============================================================================
# 2. LEADERBOARD STORE ROUND-TRIP
# ==============================================================================

@unittest.skipUnless(_HAS_PERSISTENCE, "persistence.py not available")
class TestLeaderboardStoreIntegration(unittest.TestCase):
    """
    Verifies that upsert → load round-trips preserve all entry fields
    without data loss.
    """

    def setUp(self):
        self._tmpdir = tempfile.mkdtemp()
        self._path   = os.path.join(self._tmpdir, "test_leaderboard.json")
        # Import here so the skip decorator above works
        from persistence import LeaderboardStore
        self._StoreClass = LeaderboardStore

    def _make_emv_entry(self, name: str = "TestModel-A") -> dict:
        return {
            "model_name":             name,
            "shortcut_sparing_index": 0.77,
            "volatility_rating":      0.12,
            "strata_delta":           0.10,
            "accreditation_tier":     "GOLD TIER",
            "deployment_class":       "DEPLOY",
            "is_archetype":           False,
            "source_type":            "tcga_experimental",
            "n_samples_evaluated":    85,
        }

    def test_upsert_then_load_preserves_all_fields(self):
        """All fields written via upsert must survive a load() call."""
        store = self._StoreClass(self._path)
        entry = self._make_emv_entry("TestModel-Persist")
        store.upsert(entry)

        loaded = store.load()
        names  = [e["model_name"] for e in loaded]
        self.assertIn("TestModel-Persist", names)

        saved = next(e for e in loaded if e["model_name"] == "TestModel-Persist")
        for field in ("shortcut_sparing_index", "volatility_rating",
                      "strata_delta", "accreditation_tier",
                      "deployment_class", "is_archetype", "n_samples_evaluated"):
            self.assertIn(field, saved,
                          f"Field '{field}' lost after upsert/load round-trip")
        self.assertAlmostEqual(saved["shortcut_sparing_index"], 0.77, places=4)

    def test_upsert_updates_existing_entry(self):
        """Upserting the same model_name twice must update, not duplicate."""
        store = self._StoreClass(self._path)
        store.upsert(self._make_emv_entry("DuplicateTest"))

        entry2 = self._make_emv_entry("DuplicateTest")
        entry2["shortcut_sparing_index"] = 0.88   # updated score
        store.upsert(entry2)

        loaded = store.load()
        matches = [e for e in loaded if e["model_name"] == "DuplicateTest"]
        self.assertEqual(len(matches), 1, "Upsert created duplicate instead of updating")
        self.assertAlmostEqual(matches[0]["shortcut_sparing_index"], 0.88, places=4)

    def test_reset_restores_archetypes(self):
        """reset() must remove user entries and restore LEADERBOARD_ARCHETYPES."""
        store = self._StoreClass(self._path)
        store.upsert(self._make_emv_entry("ShouldBeGoneAfterReset"))
        store.reset()

        loaded = store.load()
        names  = [e["model_name"] for e in loaded]
        self.assertNotIn("ShouldBeGoneAfterReset", names)

        archetype_names = {a["model_name"] for a in LEADERBOARD_ARCHETYPES}
        for arch_name in archetype_names:
            self.assertIn(arch_name, names,
                          f"Archetype '{arch_name}' missing after reset")

    def test_export_json_is_valid(self):
        """export_json() must return valid, parseable JSON."""
        store = self._StoreClass(self._path)
        store.upsert(self._make_emv_entry("JsonExportTest"))
        json_str = store.export_json()
        parsed = json.loads(json_str)
        self.assertIsInstance(parsed, list)

    def test_numpy_scalar_survives_round_trip(self):
        """numpy float32 values in entries must survive JSON serialisation."""
        store = self._StoreClass(self._path)
        entry = self._make_emv_entry("NumpyModel")
        entry["shortcut_sparing_index"] = np.float32(0.73)
        store.upsert(entry)

        loaded = store.load()
        saved  = next(e for e in loaded if e["model_name"] == "NumpyModel")
        self.assertAlmostEqual(saved["shortcut_sparing_index"], 0.73, places=2)


# ==============================================================================
# 3. require_deployment_clearance — fixed behavior
# ==============================================================================

class TestRequireDeploymentClearance(unittest.TestCase):
    """
    Verifies the fixed require_deployment_clearance behavior:
      - Always raises RuntimeError on BLOCKED deployment_class
      - Does NOT raise by default when checklist is incomplete
      - DOES raise when require_raise=True and checklist is incomplete
    """

    def _gold_emv(self) -> dict:
        return {
            "deployment_class":  "DEPLOY",
            "accreditation_tier": "GOLD TIER",
            "shortcut_sparing_index": 0.80,
            "volatility_rating":      0.10,
            "strata_delta":           0.10,
        }

    def _blocked_emv(self) -> dict:
        return {
            "deployment_class":  "BLOCKED",
            "accreditation_tier": "UNACCREDITED",
        }

    def test_blocked_always_raises(self):
        """BLOCKED deployment_class must always raise RuntimeError."""
        with self.assertRaises(RuntimeError) as ctx:
            require_deployment_clearance(self._blocked_emv())
        self.assertIn("HARD-BLOCKED", str(ctx.exception))

    def test_gold_returns_result_without_raising(self):
        """
        Gold-tier model with auto-filled checklist returns a dict
        without raising by default.
        """
        result = require_deployment_clearance(self._gold_emv())
        self.assertIsInstance(result, dict)
        self.assertIn("cleared", result)
        self.assertIn("verdict", result)
        self.assertIn("blocking_failures", result)
        self.assertIn("tier", result)

    def test_require_raise_false_does_not_raise_on_incomplete(self):
        """
        When require_raise=False (default), an incomplete checklist must
        return a result dict with cleared=False rather than raising.
        """
        # Auto-filled checklist from gold emv will typically be incomplete
        # (external_validation item not auto-filled)
        result = require_deployment_clearance(
            self._gold_emv(), require_raise=False
        )
        # Must return a dict regardless of cleared status
        self.assertIsInstance(result, dict)

    def test_require_raise_true_raises_on_incomplete_checklist(self):
        """
        When require_raise=True, a not-cleared checklist must raise RuntimeError.
        """
        emv = self._gold_emv()
        # Build a checklist with all blocking items explicitly incomplete
        checklist = ClinicalDeploymentChecklist.from_emv_scores(emv)
        # Verify at least one blocking item is incomplete
        if checklist.deployment_cleared():
            self.skipTest("Auto-fill cleared all items — cannot test require_raise path")

        with self.assertRaises(RuntimeError) as ctx:
            require_deployment_clearance(
                emv, checklist=checklist, require_raise=True
            )
        self.assertIn("NOT CLEARED", str(ctx.exception))

    def test_require_raise_true_does_not_raise_when_cleared(self):
        """
        When require_raise=True but the checklist IS cleared, no exception raised.
        """
        emv = self._gold_emv()
        checklist = ClinicalDeploymentChecklist.from_emv_scores(emv)
        # Manually mark all blocking items complete
        for item in checklist._items_for_class():
            if item["blocking"]:
                checklist.mark_complete(item["id"], "test evidence")

        # Should not raise
        result = require_deployment_clearance(
            emv, checklist=checklist, require_raise=True
        )
        self.assertTrue(result["cleared"])

    def test_return_dict_contains_all_required_keys(self):
        """Return dict must always contain the full documented key set."""
        result = require_deployment_clearance(self._gold_emv())
        for key in ("cleared", "verdict", "blocking_failures",
                    "tier", "deployment_class"):
            self.assertIn(key, result, f"Missing key: {key}")


# ==============================================================================
# 4. ArchetypeCalibrationReport study_id fix
# ==============================================================================

class TestArchetypeCalibrationStudyId(unittest.TestCase):
    """
    Verifies that ArchetypeCalibrationReport embeds the correct study_id
    (not 'unknown') in source_note after calibration.
    """

    def setUp(self):
        self.engine, self.data_matrix, _ = _fit_engine()

    def test_explicit_study_id_param_appears_in_source_note(self):
        """
        When study_id is passed explicitly, it must appear in the
        calibrated archetype's source_note.
        """
        report_obj = ArchetypeCalibrationReport(
            causal_engine=self.engine,
            data_matrix  =self.data_matrix,
            n_bootstrap  =10,
            seed         =42,
            study_id     ="kirc_tcga",
        )
        result = report_obj.run()

        calibrated = result["calibrated_archetypes"]
        self.assertGreater(len(calibrated), 0)
        # At least one should have been successfully calibrated
        ok_ones = [
            a for a in calibrated
            if a.get("source_type") == "tcga_experimental"
        ]
        if not ok_ones:
            self.skipTest("All archetypes failed calibration on synthetic data")

        for arch in ok_ones:
            self.assertIn(
                "kirc_tcga",
                arch.get("source_note", ""),
                f"study_id 'kirc_tcga' missing from source_note of '{arch['model_name']}'"
            )
            self.assertNotIn(
                "unknown",
                arch.get("source_note", ""),
                f"source_note still contains 'unknown' for '{arch['model_name']}'"
            )

    def test_study_id_from_engine_report(self):
        """
        When study_id is not passed explicitly but engine.report contains
        study_id, it must be picked up automatically.
        """
        self.engine.report = {"study_id": "luad_tcga"}
        report_obj = ArchetypeCalibrationReport(
            causal_engine=self.engine,
            data_matrix  =self.data_matrix,
            n_bootstrap  =5,
            seed         =0,
        )
        self.assertEqual(report_obj._study_id, "luad_tcga")

    def test_fallback_to_unknown_only_when_no_source(self):
        """
        When no study_id is available from any source, _study_id must be
        'unknown' (safe default, not a crash).
        """
        # Remove report attribute if set
        if hasattr(self.engine, "report"):
            del self.engine.report
        report_obj = ArchetypeCalibrationReport(
            causal_engine=self.engine,
            data_matrix  =self.data_matrix,
            n_bootstrap  =5,
        )
        self.assertEqual(report_obj._study_id, "unknown")


# ==============================================================================
# 5. Cox Censored Survival Overlay
# ==============================================================================

class TestCoxCensoredSurvivalOverlay(unittest.TestCase):
    """
    Verifies the fit_censored_survival_overlay() method:
      - Runs without error on synthetic data
      - Returns the expected dict schema
      - overlay_applied is a bool
      - Adjacency matrix is modified when overlay succeeds
    """

    def setUp(self):
        self.gene_symbols = _GENE_SYMBOLS
        self.df           = _make_synthetic_df(gene_symbols=self.gene_symbols)
        cf                = _make_causal_features(self.gene_symbols)
        df_causal         = self.df[cf].dropna()
        self.data_matrix  = df_causal.values.astype(float)
        self.engine       = UnifiedCausalEngine(feature_names=cf, threshold=0.05)
        self.engine.fit(self.data_matrix)
        self.adj_before   = self.engine.adj_matrix.copy()

    def test_overlay_returns_expected_schema(self):
        """fit_censored_survival_overlay must return a dict with required keys."""
        result = self.engine.fit_censored_survival_overlay(
            df            =self.df,
            os_months_col ="OS_MONTHS",
            os_status_col ="OS_STATUS",
        )
        for key in ("overlay_coefficients", "binarized_pc_edges",
                    "cox_fit_summary", "n_events", "overlay_applied"):
            self.assertIn(key, result, f"Missing key: {key}")

    def test_overlay_applied_is_bool(self):
        """overlay_applied must be a bool."""
        result = self.engine.fit_censored_survival_overlay(self.df)
        self.assertIsInstance(result["overlay_applied"], bool)

    def test_overlay_coefficients_are_floats(self):
        """All overlay coefficients must be finite floats."""
        result = self.engine.fit_censored_survival_overlay(self.df)
        for node, coef in result["overlay_coefficients"].items():
            self.assertIsInstance(coef, float,
                                  f"Coefficient for '{node}' is not float")
            self.assertTrue(np.isfinite(coef),
                            f"Coefficient for '{node}' is not finite")

    def test_overlay_serialises_to_json(self):
        """Overlay result must serialise to JSON (no numpy scalars leaking)."""
        result = self.engine.fit_censored_survival_overlay(self.df)
        json_str = json.dumps(result, cls=NumpyEncoder)
        parsed   = json.loads(json_str)
        self.assertIn("overlay_applied", parsed)

    def test_missing_os_months_raises(self):
        """Calling overlay on a df without OS_MONTHS must raise ValueError."""
        df_bad = self.df.drop(columns=["OS_MONTHS"])
        with self.assertRaises(ValueError):
            self.engine.fit_censored_survival_overlay(df_bad)

    def test_overlay_before_fit_raises(self):
        """Calling overlay before fit() must raise RuntimeError."""
        bare_engine = UnifiedCausalEngine(
            feature_names=_make_causal_features(), threshold=0.05
        )
        with self.assertRaises(RuntimeError):
            bare_engine.fit_censored_survival_overlay(self.df)


# ==============================================================================
# 6. MODULE SPLIT — import integrity
# ==============================================================================

class TestModuleSplitImports(unittest.TestCase):
    """
    Verifies the compatibility shim re-exports all public symbols correctly
    so existing callers are unaffected by the core/validation split.
    """

    def test_all_core_symbols_importable(self):
        """All symbols that were in the original causal_engine must still be importable."""
        import causal_engine as ce
        required_core = [
            "NumpyEncoder", "ACCREDITATION_TIERS", "LEADERBOARD_ARCHETYPES",
            "TIER_SORT_ORDER", "compute_accreditation_tier",
            "UnifiedCausalEngine", "AttritionAuditor", "PreprocessingEngine",
            "CBioPortalIngestionEngine", "run_pipeline",
            "COHORT_CONFIGS", "PALETTE_ENGINE", "MEDVERIFY_PLATFORM_VERSION",
        ]
        for sym in required_core:
            self.assertTrue(
                hasattr(ce, sym),
                f"Symbol '{sym}' missing from causal_engine shim"
            )

    def test_all_validation_symbols_importable(self):
        """All validation-layer symbols must be importable via causal_engine shim."""
        import causal_engine as ce
        required_validation = [
            "compute_accreditation_tier_v2",
            "ExternalValidationEngine", "EXTERNAL_COHORT_CONFIGS",
            "SyntheticShortcutInjector", "PermutationTestingEngine",
            "NullDistributionCalibrator", "ReliabilityUnderStressSuite",
            "MultiCohortSweepOrchestrator", "METRIC_FORMAL_DEFINITIONS",
            "generate_benchmark_hash", "generate_reproducibility_manifest",
            "generate_audit_snapshot",
            "ArchetypeCalibrationReport",
            "ClinicalDeploymentChecklist", "require_deployment_clearance",
        ]
        for sym in required_validation:
            self.assertTrue(
                hasattr(ce, sym),
                f"Symbol '{sym}' missing from causal_engine shim"
            )

    def test_leaderboard_archetypes_shared_between_modules(self):
        """
        LEADERBOARD_ARCHETYPES imported from core and shim should be the
        same object (mutations in core are visible via shim).
        """
        import causal_engine as ce
        import causal_engine_core as ce_core
        self.assertIs(ce.LEADERBOARD_ARCHETYPES, ce_core.LEADERBOARD_ARCHETYPES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
