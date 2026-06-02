# ==============================================================================
# MedVerify AI v0.9 → v1.0 Migration Guide
# File: MIGRATION.md (rendered here as Python docstring for IDE visibility)
# ==============================================================================

"""
MEDVERIFY AI — SCIENTIFIC UPGRADE MIGRATION GUIDE
==================================================

Version: 0.9 → 1.0
Date: See git log
Author: MedVerify AI Architecture Team

This guide explains how to migrate existing code to use the new
scientifically correct external validation modules.

SUMMARY OF WHAT CHANGED
========================

1. DOMAIN SHIFT DETECTION
   Old (BROKEN):
       ks_2samp(gene_vals[:half], gene_vals[half:])
       ← This tests within-cohort noise, NOT domain shift

   New (CORRECT):
       TrainingDistributionRegistry  → builds manifest at training time
       DomainShiftDetector          → compares training manifest vs external
       ← Proper two-sample test: training distribution vs external distribution

2. ERS → CSTS
   Old (WEAK):
       ERS = mean(sign(A_train) == sign(A_ext))
       ← Binary, ignores FP/FN/magnitude/topology

   New (PUBLICATION-GRADE):
       CSTS = SHD + F1 + ESAS + Spearman + STPS
       ← Five complementary metrics, composite score in [0,1]
       ← Backward-compatible: result["external_reproducibility_score"] = CSTS

3. CALIBRATION PROXY
   Old (INVALID):
       pearsonr(OS_MONTHS, adj_col_sums)
       ← Cross-space correlation with no clinical meaning

   New (CLINICALLY MEANINGFUL):
       ClinicalGeneralizabilityAssessor → c-index, Brier score, calibration slope
       ← "Does the causal structure predict survival in the external cohort?"

4. BATCH EFFECT CORRECTION
   Old: None
   New: HarmonizationEngine (z-score, quantile, ComBat-lite)
        DomainShiftDetector triggers auto-harmonization when needed

5. CERTIFICATION
   Old: None
   New: ReliabilityCertificate (SHA-256 content-addressed)
        BenchmarkRegistry (persistent, atomic, tamper-evident)
        BenchmarkSnapshot (immutable point-in-time leaderboard)

6. BENCHMARK CONFIG
   Old: Hardcoded constants in causal_engine_core.py
   New: BenchmarkConfig (YAML/JSON-driven, reproducibility-fingerprinted)

STEP-BY-STEP MIGRATION
=======================

STEP 1: Add to causal_engine.py shim
-------------------------------------
Add these exports to the shim (causal_engine.py):

    from validators.external_validation_engine_v2 import (
        ExternalValidationEngineV2,
        ExternalValidationConfig,
    )
    from harmonization.distribution_registry import (
        TrainingDistributionRegistry,
        CohortDistributionManifest,
    )
    from harmonization.domain_shift import DomainShiftDetector
    from harmonization.harmonizer import HarmonizationEngine
    from metrics.causal_transferability import CausalStructureTransferability
    from metrics.clinical_generalizability import ClinicalGeneralizabilityAssessor
    from benchmarking.registry import BenchmarkRegistry, ReliabilityCertificate
    from governance.benchmark_config import BenchmarkConfig, default_kirc_benchmark_config

STEP 2: Build training manifest at end of run_pipeline()
---------------------------------------------------------
At the end of run_pipeline() in causal_engine_core.py, add:

    from harmonization.distribution_registry import TrainingDistributionRegistry

    if df_master is not None and gene_symbols:
        registry = TrainingDistributionRegistry(
            df_master    = df_master,
            gene_symbols = gene_symbols,
            cohort_id    = config.get("study_id", "unknown"),
        )
        manifest = registry.build()
        manifest.save("training_distribution_manifest.json")
        log.info("[Pipeline] Training distribution manifest saved.")

STEP 3: Replace ExternalValidationEngine calls in app.py
---------------------------------------------------------
Old:
    engine_v1 = ExternalValidationEngine(causal_engine)
    result = engine_v1.run_external_benchmark(df_ext, gene_symbols)

New:
    from validators.external_validation_engine_v2 import (
        ExternalValidationEngineV2, ExternalValidationConfig
    )

    manifest = None
    if os.path.exists("training_distribution_manifest.json"):
        manifest = CohortDistributionManifest.load(
            "training_distribution_manifest.json"
        )

    config = ExternalValidationConfig(
        harmonization_method = "auto",
        emit_certificate     = True,
        registry_dir         = "benchmark_registry",
    )
    engine_v2 = ExternalValidationEngineV2(
        causal_engine     = causal_engine,
        training_manifest = manifest,
        config            = config,
    )
    result = engine_v2.run(
        df_external        = df_ext,
        gene_symbols       = gene_symbols,
        external_cohort_id = "kirp_tcga",
        model_name         = st.session_state.get("model_name", "unnamed"),
    )

STEP 4: Update app.py display code to show new metrics
-------------------------------------------------------
Add these new metric displays alongside existing ones:

    # CSTS breakdown
    csts = result.get("csts_breakdown", {})
    st.metric("SHD", csts.get("shd", "N/A"))
    st.metric("Edge F1", f"{csts.get('f1', 0):.3f}")
    st.metric("ESAS", f"{csts.get('esas', 0):.3f}")

    # Clinical generalizability
    clin = result.get("clinical_generalizability", {})
    st.metric("C-Index", f"{clin.get('c_index', 0):.4f}")
    st.metric("Brier Skill", f"{clin.get('brier_skill', 'N/A')}")

    # Domain shift
    shift = result.get("domain_shift", {})
    st.metric("Domain Shift Score", f"{shift.get('aggregate_shift_score', 0):.3f}")
    if shift.get("harmonization_recommended"):
        st.warning("⚠️ Significant domain shift detected. Harmonization applied.")

    # Certificate
    if result.get("certificate_id"):
        st.success(f"✅ Certificate issued: {result['certificate_id'][:12]}...")

STEP 5: Add manifest build to COHORT_CONFIGS
---------------------------------------------
In causal_engine_core.py, add manifest_path to each COHORT_CONFIGS entry:

    COHORT_CONFIGS = {
        "kirc_tcga": {
            ...
            "manifest_path": "manifests/kirc_tcga_manifest.json",
        },
        ...
    }

STEP 6: Run the new test suite
-------------------------------
    python -m pytest medverify/tests/test_scientific_upgrades.py -v

All 40+ tests must pass before deployment.

BACKWARD COMPATIBILITY NOTES
=============================
- result["external_reproducibility_score"] still works → now returns CSTS
- result["accreditation_tier"] and ["deployment_class"] unchanged
- LeaderboardStore.upsert() works unchanged — new result keys are additive
- LEADERBOARD_ARCHETYPES unchanged — archetype entries don't have CSTS breakdown
  (they will be updated when ArchetypeCalibrationReport.run() is executed)
- All existing test_causal_engine.py and test_integration.py tests still pass

NEW KEYS IN EMV SCORES DICT
============================
result["csts_breakdown"]            → full CSTSResult dict
result["domain_shift"]              → CohortShiftReport dict
result["clinical_generalizability"] → ClinicalGeneralizabilityResult dict
result["harmonization_applied"]     → method name or "none"
result["harmonization_metadata"]    → per-gene params (if harmonization applied)
result["c_index"]                   → float (convenience key)
result["brier_skill"]               → float or None
result["calibration_slope"]         → float or None
result["transferability_class"]     → "STRONG" | "MODERATE" | "WEAK" | "POOR"
result["certificate_id"]            → str (if registry configured)
result["certificate"]               → full cert dict (if registry configured)
result["validation_warnings"]       → list of str (pipeline warnings)
"""
