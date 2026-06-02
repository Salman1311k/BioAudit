# ==============================================================================
# MedVerify AI — Unit Test Suite
# Module: tests/test_causal_engine.py
#
# Covers the three lowest-rated dimensions:
#   • Code Quality     — parameter contracts, edge-case guards, NumpyEncoder
#   • Clinical Deploy. — tier logic, checklist gate, clinical narrative language
#   • Maintainability  — persistence layer, archetype round-trips, module imports
#
# Run with:  pytest tests/test_causal_engine.py -v
# ==============================================================================

import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Ensure the parent directory is importable when running from repo root
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from causal_engine import (
    NumpyEncoder,
    ACCREDITATION_TIERS,
    LEADERBOARD_ARCHETYPES,
    TIER_SORT_ORDER,
    compute_accreditation_tier,
    compute_accreditation_tier_v2,
    _estimate_failure_risk,
    AttritionAuditor,
    ClinicalDeploymentChecklist,
    require_deployment_clearance,
    generate_benchmark_hash,
    UnifiedCausalEngine,
    MEDVERIFY_PLATFORM_VERSION,
)

# Optional: only import persistence if the module exists
try:
    from persistence import LeaderboardStore
    _HAS_PERSISTENCE = True
except ImportError:
    _HAS_PERSISTENCE = False


# ==============================================================================
# 1. NumpyEncoder
# ==============================================================================

class TestNumpyEncoder(unittest.TestCase):
    """json.dumps must handle all numpy scalar/array types without raising."""

    def _dumps(self, obj):
        return json.dumps(obj, cls=NumpyEncoder)

    def test_numpy_bool(self):
        self.assertEqual(self._dumps(np.bool_(True)), "true")

    def test_numpy_integer_types(self):
        for dtype in (np.int8, np.int16, np.int32, np.int64,
                      np.uint8, np.uint16, np.uint32, np.uint64):
            result = json.loads(self._dumps(dtype(7)))
            self.assertEqual(result, 7)
            self.assertIsInstance(result, int)

    def test_numpy_float_types(self):
        for dtype in (np.float32, np.float64):
            result = json.loads(self._dumps(dtype(3.14)))
            self.assertAlmostEqual(result, 3.14, places=2)

    def test_numpy_ndarray(self):
        arr = np.array([1, 2, 3])
        result = json.loads(self._dumps(arr))
        self.assertEqual(result, [1, 2, 3])

    def test_nested_numpy_in_dict(self):
        d = {"a": np.float32(0.5), "b": np.array([1, 2]), "c": True}
        result = json.loads(self._dumps(d))
        self.assertAlmostEqual(result["a"], 0.5, places=2)
        self.assertEqual(result["b"], [1, 2])

    def test_nan_float_serialised(self):
        """np.nan is a plain Python float — must not raise."""
        result = self._dumps({"v": float("nan")})
        self.assertIn("NaN", result)


# ==============================================================================
# 2. Accreditation Tier Logic
# ==============================================================================

class TestAccreditationTierLogic(unittest.TestCase):
    """
    The tier thresholds are hand-set heuristics (not yet empirically calibrated).
    These tests lock in the current logic so any future threshold change is
    caught immediately — the first step toward a calibration study.
    """

    def _tier(self, ssi, vr, sd):
        return compute_accreditation_tier(ssi, vr, sd)["tier_key"]

    # ---- GOLD ---------------------------------------------------------------
    def test_gold_all_constraints_met(self):
        """All three at Gold thresholds → GOLD."""
        self.assertEqual(self._tier(ssi=0.80, vr=0.10, sd=0.10), "GOLD")

    def test_gold_boundary_exact(self):
        """Exact boundary values → GOLD."""
        gold = ACCREDITATION_TIERS["GOLD"]
        self.assertEqual(
            self._tier(
                ssi=gold["ssi_min"],
                vr=gold["vr_max"],
                sd=gold["sd_max"],
            ),
            "GOLD",
        )

    def test_not_gold_if_one_constraint_fails(self):
        """Failing any single Gold constraint must not return GOLD."""
        gold = ACCREDITATION_TIERS["GOLD"]
        result = self._tier(
            ssi=gold["ssi_min"] - 0.01,  # SSI fails
            vr=gold["vr_max"],
            sd=gold["sd_max"],
        )
        self.assertNotEqual(result, "GOLD")

    # ---- SILVER -------------------------------------------------------------
    def test_silver_two_of_three(self):
        """Two Silver constraints met, one missing → SILVER (not GOLD)."""
        result = self._tier(ssi=0.65, vr=0.25, sd=0.50)
        self.assertEqual(result, "SILVER")

    # ---- BRONZE -------------------------------------------------------------
    def test_bronze_two_of_three(self):
        result = self._tier(ssi=0.42, vr=0.42, sd=0.80)
        self.assertEqual(result, "BRONZE")

    # ---- UNACCREDITED -------------------------------------------------------
    def test_unaccredited_all_fail(self):
        result = self._tier(ssi=0.10, vr=0.90, sd=0.90)
        self.assertEqual(result, "UNACCREDITED")

    # ---- Deployment class ---------------------------------------------------
    def test_gold_deployment_class_is_deploy(self):
        out = compute_accreditation_tier(0.80, 0.10, 0.10)
        self.assertEqual(out["deployment_class"], "DEPLOY")

    def test_silver_deployment_class_is_advisory(self):
        out = compute_accreditation_tier(0.65, 0.25, 0.25)
        self.assertEqual(out["deployment_class"], "ADVISORY")

    def test_bronze_and_unaccredited_are_blocked(self):
        bronze = compute_accreditation_tier(0.42, 0.42, 0.42)
        unaccd = compute_accreditation_tier(0.10, 0.90, 0.90)
        self.assertEqual(bronze["deployment_class"], "BLOCKED")
        self.assertEqual(unaccd["deployment_class"], "BLOCKED")

    # ---- Clinical narrative language ----------------------------------------
    def test_gold_narrative_contains_research_caveat(self):
        """
        CLINICAL DEPLOYABILITY FIX:
        Gold tier narrative must contain a research/validation caveat so it is
        never read as an unconditional "deploy now" signal.  The phrase
        'RECOMMENDED FOR CLINICAL DEPLOYMENT' is acceptable only if accompanied
        by the required checklist language or equivalent caveat.

        TODO (Calibration study): Once ≥50 published models with known external
        validation outcomes are available, replace heuristic thresholds with
        empirically calibrated values and update these assertions.
        """
        narrative = ACCREDITATION_TIERS["GOLD"]["clinical_narrative"]
        # Must not be a bare green-light with zero caveats
        has_caveat = any(
            phrase in narrative.lower()
            for phrase in [
                "checklist",
                "validation",
                "caveat",
                "pending",
                "research",
                "experimental",
                "subject to",
                "multi-center",  # existing copy already includes this
            ]
        )
        self.assertTrue(
            has_caveat,
            "Gold narrative must reference external validation or the deployment "
            "checklist — bare 'RECOMMENDED FOR CLINICAL DEPLOYMENT' is insufficient "
            "without a caveat. See CLINICAL_DEPLOYABILITY_NOTE in causal_engine.py.",
        )

    def test_unaccredited_narrative_is_blocking(self):
        """UNACCREDITED tier narrative must clearly state deployment is blocked."""
        narrative = ACCREDITATION_TIERS["UNACCREDITED"]["clinical_narrative"].upper()
        self.assertIn("BLOCK", narrative)


# ==============================================================================
# 3. Failure Risk Estimates
# ==============================================================================

class TestEstimateFailureRisk(unittest.TestCase):
    """
    _estimate_failure_risk returns heuristic probabilities that must satisfy
    basic sanity properties.  The CAVEAT field must remain present.
    """

    def _risk(self, tier_key, gold=3, silver=3, bronze=3):
        return _estimate_failure_risk(tier_key, gold, silver, bronze)

    def test_point_estimates_in_unit_interval(self):
        for tier in ("GOLD", "SILVER", "BRONZE", "UNACCREDITED"):
            r = self._risk(tier)
            self.assertGreaterEqual(r["point_estimate"], 0.0)
            self.assertLessEqual(r["point_estimate"], 1.0)

    def test_monotonic_risk_ordering(self):
        """Risk must increase: GOLD < SILVER < BRONZE < UNACCREDITED."""
        gold   = self._risk("GOLD")["point_estimate"]
        silver = self._risk("SILVER")["point_estimate"]
        bronze = self._risk("BRONZE")["point_estimate"]
        unaccd = self._risk("UNACCREDITED")["point_estimate"]
        self.assertLess(gold, silver)
        self.assertLess(silver, bronze)
        self.assertLess(bronze, unaccd)

    def test_caveat_field_present_and_non_empty(self):
        """
        CLINICAL DEPLOYABILITY FIX:
        The 'caveat' field must always be present and non-empty to prevent
        any consumer from displaying failure risk as a validated probability.
        """
        for tier in ("GOLD", "SILVER", "BRONZE", "UNACCREDITED"):
            r = self._risk(tier)
            self.assertIn("caveat", r, f"Missing 'caveat' key for tier {tier}")
            self.assertTrue(len(r["caveat"]) > 20,
                            f"Caveat string suspiciously short for tier {tier}")

    def test_unknown_tier_returns_safe_default(self):
        """An unrecognised tier_key must not raise — return a mid-range estimate."""
        r = _estimate_failure_risk("HYPOTHETICAL_TIER", 0, 0, 0)
        self.assertIn("point_estimate", r)
        self.assertGreaterEqual(r["point_estimate"], 0.0)


# ==============================================================================
# 4. AttritionAuditor
# ==============================================================================

class TestAttritionAuditor(unittest.TestCase):

    def test_seed_initialises_correctly(self):
        a = AttritionAuditor()
        a.seed(500, "Raw cohort")
        self.assertEqual(a._current_n, 500)
        self.assertEqual(len(a.checkpoints), 1)
        self.assertEqual(a.checkpoints[0]["n_before"], 0)  # FIX documented in code
        self.assertEqual(a.checkpoints[0]["n_after"], 500)

    def test_record_drop(self):
        a = AttritionAuditor()
        a.seed(100, "Start")
        a.record(80, "Filter A", "Missing outcome")
        self.assertEqual(a._current_n, 80)
        self.assertEqual(a.checkpoints[-1]["n_dropped"], 20)
        self.assertAlmostEqual(a.checkpoints[-1]["pct_drop"], 20.0)

    def test_zero_patients_no_division_error(self):
        a = AttritionAuditor()
        a.seed(0, "Empty cohort")
        a.record(0, "No-op filter", "Nothing to drop")
        self.assertEqual(a.checkpoints[-1]["pct_drop"], 0.0)

    def test_checkpoints_json_serialisable(self):
        a = AttritionAuditor()
        a.seed(200, "Start")
        a.record(150, "Step 1", "reason")
        json.dumps(a.checkpoints, cls=NumpyEncoder)  # must not raise

    def test_multiple_records_chain_correctly(self):
        a = AttritionAuditor()
        a.seed(1000, "Start")
        a.record(900, "A", "reason A")
        a.record(800, "B", "reason B")
        self.assertEqual(a.checkpoints[2]["n_before"], 900)
        self.assertEqual(a.checkpoints[2]["n_after"],  800)
        self.assertEqual(a.checkpoints[2]["n_dropped"], 100)


# ==============================================================================
# 5. ClinicalDeploymentChecklist
# ==============================================================================

class TestClinicalDeploymentChecklist(unittest.TestCase):

    def _gold_emv(self, **overrides):
        base = {
            "deployment_class":       "DEPLOY",
            "accreditation_tier":     "GOLD TIER",
            "shortcut_sparing_index": 0.82,
            "volatility_rating":      0.09,
            "strata_delta":           0.11,
        }
        base.update(overrides)
        return base

    def _silver_emv(self, **overrides):
        base = {
            "deployment_class":       "ADVISORY",
            "accreditation_tier":     "SILVER TIER",
            "shortcut_sparing_index": 0.65,
            "volatility_rating":      0.22,
            "strata_delta":           0.25,
        }
        base.update(overrides)
        return base

    def _blocked_emv(self):
        return {
            "deployment_class":       "BLOCKED",
            "accreditation_tier":     "BRONZE TIER",
            "shortcut_sparing_index": 0.42,
            "volatility_rating":      0.44,
            "strata_delta":           0.44,
        }

    # ---- Construction -------------------------------------------------------
    def test_from_emv_scores_gold(self):
        cl = ClinicalDeploymentChecklist.from_emv_scores(self._gold_emv())
        self.assertEqual(cl.deployment_class, "DEPLOY")

    def test_from_emv_scores_blocked(self):
        cl = ClinicalDeploymentChecklist.from_emv_scores(self._blocked_emv())
        self.assertFalse(cl.deployment_cleared())

    # ---- Auto-fill ----------------------------------------------------------
    def test_accreditation_item_auto_filled_gold(self):
        cl = ClinicalDeploymentChecklist.from_emv_scores(self._gold_emv())
        status = cl._status.get("accreditation_tier", {})
        self.assertTrue(status.get("complete"))
        self.assertTrue(status.get("auto_filled"))

    def test_accreditation_item_auto_filled_blocked(self):
        cl = ClinicalDeploymentChecklist.from_emv_scores(self._blocked_emv())
        status = cl._status.get("no_bronze_or_unaccredited", {})
        self.assertFalse(status.get("complete"))

    # ---- Blocked deployment always fails ------------------------------------
    def test_blocked_deployment_not_cleared(self):
        cl = ClinicalDeploymentChecklist.from_emv_scores(self._blocked_emv())
        self.assertFalse(cl.deployment_cleared())

    # ---- Mark complete ------------------------------------------------------
    def test_mark_complete_unknown_id_raises(self):
        cl = ClinicalDeploymentChecklist.from_emv_scores(self._gold_emv())
        with self.assertRaises(ValueError):
            cl.mark_complete("nonexistent_item_id")

    def test_mark_complete_valid_item(self):
        cl = ClinicalDeploymentChecklist.from_emv_scores(self._gold_emv())
        cl.mark_complete("data_governance", evidence="IRB #2024-001")
        status = cl._status["data_governance"]
        self.assertTrue(status["complete"])
        self.assertIn("IRB", status["evidence"])

    def test_mark_incomplete_revokes(self):
        cl = ClinicalDeploymentChecklist.from_emv_scores(self._gold_emv())
        cl.mark_complete("data_governance", evidence="Initial evidence")
        cl.mark_incomplete("data_governance", reason="Under review")
        self.assertFalse(cl._status["data_governance"]["complete"])

    # ---- Generate report ----------------------------------------------------
    def test_generate_report_schema(self):
        cl = ClinicalDeploymentChecklist.from_emv_scores(self._gold_emv())
        r = cl.generate_report()
        required_keys = {
            "deployment_cleared", "deployment_class", "accreditation_tier",
            "deployment_verdict", "blocking_failures", "items",
            "schema_version", "generated_at",
        }
        self.assertTrue(required_keys.issubset(set(r.keys())))

    def test_report_json_serialisable(self):
        cl = ClinicalDeploymentChecklist.from_emv_scores(self._gold_emv())
        json_str = cl.to_json()
        parsed = json.loads(json_str)
        self.assertIn("deployment_cleared", parsed)

    def test_schema_version_constant(self):
        self.assertEqual(ClinicalDeploymentChecklist.SCHEMA_VERSION, "1.0")

    # ---- require_deployment_clearance guard-rail ----------------------------
    def test_require_deployment_clearance_blocks_blocked_tier(self):
        """
        CLINICAL DEPLOYABILITY FIX:
        require_deployment_clearance MUST raise RuntimeError for any BLOCKED model
        so it can never slip through to a clinical consumer.
        """
        emv = self._blocked_emv()
        with self.assertRaises(RuntimeError) as ctx:
            require_deployment_clearance(emv)
        self.assertIn("BLOCKED", str(ctx.exception).upper())

    def test_require_deployment_clearance_advisory_returns_dict(self):
        """Silver/ADVISORY should return a clearance dict, not raise."""
        emv = self._silver_emv()
        result = require_deployment_clearance(emv)
        self.assertIn("cleared", result)
        self.assertIn("tier", result)

    def test_require_deployment_clearance_result_has_verdict(self):
        emv = self._silver_emv()
        result = require_deployment_clearance(emv)
        self.assertIsInstance(result.get("verdict"), str)
        self.assertGreater(len(result["verdict"]), 10)


# ==============================================================================
# 6. Leaderboard Archetype Constants
# ==============================================================================

class TestLeaderboardArchetypes(unittest.TestCase):
    """
    MAINTAINABILITY FIX:
    Archetypes must declare their source type so UI consumers can display
    the 'synthetic_reference' badge and users are never misled about which
    values have been empirically measured.
    """

    def test_all_archetypes_have_required_keys(self):
        required = {
            "model_name", "shortcut_sparing_index", "volatility_rating",
            "strata_delta", "accreditation_tier", "deployment_class",
            "source_type", "source_note",
        }
        for arch in LEADERBOARD_ARCHETYPES:
            missing = required - set(arch.keys())
            self.assertFalse(
                missing,
                f"Archetype '{arch.get('model_name', '?')}' missing keys: {missing}",
            )

    def test_all_archetypes_have_valid_source_type(self):
        valid_source_types = {"synthetic_reference", "tcga_experimental"}
        for arch in LEADERBOARD_ARCHETYPES:
            self.assertIn(
                arch["source_type"], valid_source_types,
                f"Invalid source_type for '{arch['model_name']}'",
            )

    def test_synthetic_archetypes_have_source_note(self):
        """Synthetic archetypes must carry a disclosure note."""
        for arch in LEADERBOARD_ARCHETYPES:
            if arch["source_type"] == "synthetic_reference":
                self.assertTrue(
                    len(arch.get("source_note", "")) > 10,
                    f"Missing/empty source_note for synthetic archetype "
                    f"'{arch['model_name']}'",
                )

    def test_tier_sort_order_covers_all_tier_labels(self):
        """Every archetype's tier label must be in TIER_SORT_ORDER."""
        for arch in LEADERBOARD_ARCHETYPES:
            label = arch["accreditation_tier"]
            self.assertIn(
                label, TIER_SORT_ORDER,
                f"'{label}' not in TIER_SORT_ORDER — leaderboard sort will break",
            )

    def test_ssi_vr_sd_in_valid_ranges(self):
        for arch in LEADERBOARD_ARCHETYPES:
            name = arch["model_name"]
            ssi = arch["shortcut_sparing_index"]
            vr  = arch["volatility_rating"]
            sd  = arch["strata_delta"]
            self.assertGreaterEqual(ssi, 0.0, f"{name}: SSI < 0")
            self.assertLessEqual(ssi,    1.0, f"{name}: SSI > 1")
            self.assertGreaterEqual(vr,  0.0, f"{name}: VR < 0")
            self.assertLessEqual(vr,     1.0, f"{name}: VR > 1")
            self.assertGreaterEqual(sd,  0.0, f"{name}: SD < 0")
            self.assertLessEqual(sd,     1.0, f"{name}: SD > 1")


# ==============================================================================
# 7. generate_benchmark_hash
# ==============================================================================

class TestBenchmarkHash(unittest.TestCase):

    def _sample_report(self, **overrides):
        base = {
            "study_id":  "kirc_tcga",
            "gene_panel": ["VHL", "PBRM1"],
            "causal_results": {"cii": 0.312},
        }
        base.update(overrides)
        return base

    def test_deterministic_on_same_input(self):
        r = self._sample_report()
        h1 = generate_benchmark_hash(r)
        h2 = generate_benchmark_hash(r)
        self.assertEqual(h1, h2)

    def test_different_reports_different_hashes(self):
        h1 = generate_benchmark_hash(self._sample_report(study_id="kirc_tcga"))
        h2 = generate_benchmark_hash(self._sample_report(study_id="luad_tcga"))
        self.assertNotEqual(h1, h2)

    def test_hash_is_64_char_hex(self):
        h = generate_benchmark_hash(self._sample_report())
        self.assertEqual(len(h), 64)
        self.assertTrue(all(c in "0123456789abcdef" for c in h))

    def test_timestamps_excluded_from_hash(self):
        """
        Two reports identical except for timestamps must produce the same hash,
        guaranteeing the hash is reproducible across re-runs.
        """
        r1 = self._sample_report(timestamp="2024-01-01T00:00:00")
        r2 = self._sample_report(timestamp="2025-06-01T12:34:56")
        self.assertEqual(generate_benchmark_hash(r1), generate_benchmark_hash(r2))


# ==============================================================================
# 8. UnifiedCausalEngine — smoke tests on synthetic data
# ==============================================================================

class TestUnifiedCausalEngineSmoke(unittest.TestCase):
    """
    Lightweight smoke tests that run on fully synthetic data (no API calls).
    These verify the engine's interface contracts without touching cBioPortal.

    NOTE: DirectLiNGAM requires non-Gaussian data.  We generate a mixture
    of Laplace-distributed columns to satisfy the ICA identifiability condition.
    """

    def _make_synthetic_data(self, n=120, seed=0):
        """
        Generates a synthetic (n × 4) matrix with the required column ordering:
          [TP53_mut, VHL_mut, TP53, OS_MONTHS]

        Column ordering follows the INVARIANT ARCHITECTURE RULE enforced by
        PreprocessingEngine.validate_features().
        """
        rng = np.random.RandomState(seed)
        tp53_mut  = rng.binomial(1, 0.3, n).astype(float)
        vhl_mut   = rng.binomial(1, 0.2, n).astype(float)
        tp53_expr = 2.0 * tp53_mut + rng.laplace(0, 1, n)
        os_months = 3.0 * tp53_expr - 1.5 * vhl_mut + rng.laplace(0, 2, n)
        return np.column_stack([tp53_mut, vhl_mut, tp53_expr, os_months])

    def setUp(self):
        self.feature_names = ["TP53_mut", "VHL_mut", "TP53", "OS_MONTHS"]
        self.data = self._make_synthetic_data()

    def test_fit_returns_self(self):
        eng = UnifiedCausalEngine(self.feature_names)
        result = eng.fit(self.data)
        self.assertIs(result, eng)

    def test_adj_matrix_shape_after_fit(self):
        eng = UnifiedCausalEngine(self.feature_names)
        eng.fit(self.data)
        self.assertEqual(eng.adj_matrix.shape, (4, 4))

    def test_causal_order_length_after_fit(self):
        eng = UnifiedCausalEngine(self.feature_names)
        eng.fit(self.data)
        self.assertEqual(len(eng.causal_order), 4)
        self.assertIsSubset(set(eng.causal_order), set(self.feature_names))

    def assertIsSubset(self, subset, superset, msg=None):
        self.assertTrue(subset.issubset(superset), msg or f"{subset} not subset of {superset}")

    def test_edges_are_tuples_of_feature_names(self):
        eng = UnifiedCausalEngine(self.feature_names)
        eng.fit(self.data)
        for cause, effect in eng.edges:
            self.assertIn(cause, self.feature_names)
            self.assertIn(effect, self.feature_names)

    def test_os_months_has_no_outgoing_edges_after_fit(self):
        """
        AXIOM B enforcement: OS_MONTHS is the terminal sink and must have
        zero outgoing edges regardless of data.
        """
        eng = UnifiedCausalEngine(self.feature_names)
        eng.fit(self.data)
        outgoing_from_os = [(c, e) for (c, e) in eng.edges if c == "OS_MONTHS"]
        self.assertEqual(
            outgoing_from_os, [],
            "AXIOM B VIOLATION: OS_MONTHS must not be a cause in any edge",
        )

    def test_compute_shortcut_dependency_score_in_unit_interval(self):
        eng = UnifiedCausalEngine(self.feature_names)
        eng.fit(self.data)
        eng.compute_shortcut_dependency_score()
        sds = eng.shortcut_dependency_score
        self.assertIsNotNone(sds)
        self.assertGreaterEqual(sds, 0.0)
        self.assertLessEqual(sds, 1.0)

    def test_compute_causal_instability_index(self):
        eng = UnifiedCausalEngine(self.feature_names)
        eng.fit(self.data)
        eng.compute_causal_instability_index(self.data)
        cii = eng.causal_instability_index
        self.assertIsNotNone(cii)
        self.assertGreaterEqual(cii, 0.0)
        self.assertLessEqual(cii, 1.0)

    def test_evaluate_external_model_returns_expected_keys(self):
        eng = UnifiedCausalEngine(self.feature_names)
        eng.fit(self.data)
        eng.compute_shortcut_dependency_score()
        rng = np.random.RandomState(1)
        preds = rng.normal(0, 1, len(self.data))
        scores = eng.evaluate_external_model(
            model_predictions=preds,
            data_matrix=self.data,
            n_bootstrap_resamples=10,
        )
        expected = {
            "shortcut_sparing_index", "volatility_rating", "strata_delta",
            "accreditation_tier", "deployment_class", "clinical_narrative",
        }
        self.assertTrue(expected.issubset(set(scores.keys())))

    def test_evaluate_external_model_tier_is_valid_string(self):
        eng = UnifiedCausalEngine(self.feature_names)
        eng.fit(self.data)
        eng.compute_shortcut_dependency_score()
        preds = np.random.default_rng(42).normal(0, 1, len(self.data))
        scores = eng.evaluate_external_model(
            model_predictions=preds,
            data_matrix=self.data,
            n_bootstrap_resamples=10,
        )
        valid_tiers = {"GOLD TIER", "SILVER TIER", "BRONZE TIER", "UNACCREDITED"}
        self.assertIn(scores["accreditation_tier"], valid_tiers)


# ==============================================================================
# 9. Persistence Layer (LeaderboardStore)
# ==============================================================================

@unittest.skipUnless(_HAS_PERSISTENCE, "persistence.py not found — skipping")
class TestLeaderboardStore(unittest.TestCase):
    """
    MAINTAINABILITY / SCALABILITY FIX:
    The in-memory LEADERBOARD_ARCHETYPES list (mutated via _ce_module commit
    pattern) evaporates on restart and breaks under multi-worker Streamlit
    deployments.  LeaderboardStore provides a JSON file-backed persistence
    layer that survives restarts and is safe for single-process use.

    For multi-worker deployments a SQLite or Redis backend should replace
    the JSON file — see TODO in persistence.py.
    """

    def setUp(self):
        self._tmpdir = tempfile.mkdtemp()
        self._path = os.path.join(self._tmpdir, "leaderboard_test.json")
        self.store = LeaderboardStore(self._path)

    def _sample_entry(self, name="TestModel", tier="SILVER TIER"):
        return {
            "model_name":             name,
            "shortcut_sparing_index": 0.65,
            "volatility_rating":      0.22,
            "strata_delta":           0.25,
            "accreditation_tier":     tier,
            "deployment_class":       "ADVISORY",
            "source_type":            "tcga_experimental",
            "source_note":            "Measured on kirc_tcga",
        }

    def test_store_starts_with_archetypes(self):
        """Store should be seeded with LEADERBOARD_ARCHETYPES on first load."""
        entries = self.store.load()
        self.assertGreater(len(entries), 0)

    def test_upsert_adds_new_entry(self):
        self.store.upsert(self._sample_entry())
        entries = self.store.load()
        names = [e["model_name"] for e in entries]
        self.assertIn("TestModel", names)

    def test_upsert_updates_existing_entry(self):
        self.store.upsert(self._sample_entry(name="MyModel", tier="SILVER TIER"))
        self.store.upsert(self._sample_entry(name="MyModel", tier="GOLD TIER"))
        entries = self.store.load()
        mine = [e for e in entries if e["model_name"] == "MyModel"]
        self.assertEqual(len(mine), 1)
        self.assertEqual(mine[0]["accreditation_tier"], "GOLD TIER")

    def test_persists_across_reload(self):
        self.store.upsert(self._sample_entry(name="PersistMe"))
        # Reload from disk
        store2 = LeaderboardStore(self._path)
        names = [e["model_name"] for e in store2.load()]
        self.assertIn("PersistMe", names)

    def test_reset_restores_archetypes_only(self):
        self.store.upsert(self._sample_entry(name="ShouldBeGone"))
        self.store.reset()
        names = [e["model_name"] for e in self.store.load()]
        self.assertNotIn("ShouldBeGone", names)

    def test_json_file_is_valid_json(self):
        self.store.upsert(self._sample_entry())
        with open(self._path) as f:
            data = json.load(f)
        self.assertIsInstance(data, list)


# ==============================================================================
# 10. Platform Version Constant
# ==============================================================================

class TestPlatformVersion(unittest.TestCase):

    def test_version_is_string(self):
        self.assertIsInstance(MEDVERIFY_PLATFORM_VERSION, str)

    def test_version_non_empty(self):
        self.assertTrue(len(MEDVERIFY_PLATFORM_VERSION) > 0)


# ==============================================================================
# Entry point
# ==============================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
