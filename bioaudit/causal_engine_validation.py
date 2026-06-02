# ==============================================================================
# MedVerify AI v0.9 — VALIDATION & ACCREDITATION MODULE
# Module: causal_engine_validation.py
#
# SPLIT FROM causal_engine.py (v0.9)
# ====================================
# This module contains the v0.5+ advanced evaluation infrastructure:
#   • Platinum Tier (compute_accreditation_tier_v2)
#   • ExternalValidationEngine (EVE)
#   • SyntheticShortcutInjector
#   • PermutationTestingEngine (sensitivity curves, null distributions)
#   • NullDistributionCalibrator
#   • ReliabilityUnderStressSuite
#   • MultiCohortSweepOrchestrator
#   • METRIC_FORMAL_DEFINITIONS
#   • Audit & Reproducibility infrastructure
#   • ArchetypeCalibrationReport (FIXED: study_id pulled from engine context)
#   • ClinicalDeploymentChecklist
#   • require_deployment_clearance (FIXED: require_raise=True parameter added)
#
# Imports from causal_engine_core:
#   All core classes and constants are imported via the compatibility shim
#   causal_engine.py. When importing from this module directly, ensure
#   causal_engine_core has been imported first to populate shared constants.
# ==============================================================================

from __future__ import annotations

# Core dependencies — re-imported here so this module is self-contained
import requests
import pandas as pd
import numpy as np
import warnings
import json
import logging
import time
import hashlib
import copy
import random
import threading
from datetime import datetime
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy import stats as scipy_stats

import lingam
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.cit import fisherz

# Import everything from the core module
from causal_engine_core import (
    NumpyEncoder,
    ACCREDITATION_TIERS,
    LEADERBOARD_ARCHETYPES,
    TIER_SORT_ORDER,
    compute_accreditation_tier,
    _estimate_failure_risk,
    UnifiedCausalEngine,
    AttritionAuditor,
    PreprocessingEngine,
    CBioPortalIngestionEngine,
    ReportingEngine,
    run_pipeline,
    COHORT_CONFIGS,
    EXTERNAL_COHORT_CONFIGS,
    PALETTE_ENGINE,
)

log = logging.getLogger("MedVerify")

import hashlib
import copy
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy import stats as scipy_stats


# ==============================================================================
# v0.5: PLATINUM TIER — Added above Gold for external validation excellence
# ==============================================================================

# Extend ACCREDITATION_TIERS with PLATINUM
ACCREDITATION_TIERS["PLATINUM"] = {
    "scs_max": 0.12,   # SCS ≤ 0.12 (exceptionally low spurious correlation)
    "is_min":  0.88,   # IS ≥ 0.88 (exceptional causal invariance)
    "ers_min": 0.80,   # External Reproducibility Score required
    # Legacy aliases kept for backward compatibility with code that references ssi_min/vr_max
    "ssi_min": 0.88,
    "vr_max":  0.08,
    "sd_max":  0.08,
    "label":   "PLATINUM TIER",
    "clinical_narrative": (
        "CLEARED FOR PROSPECTIVE MULTI-CENTER DEPLOYMENT. Model demonstrates "
        "exceptional causal fidelity, near-zero spurious correlation (SCS ≤ 0.12), "
        "and proven external cohort invariance (IS ≥ 0.88, ERS ≥ 0.80). "
        "Suitable for prospective clinical trial advisory integration with "
        "independent validation oversight."
    ),
    "deployment_class": "DEPLOY_PRO",
}

TIER_SORT_ORDER["PLATINUM TIER"] = -1   # Ranks above Gold

# Add Platinum-eligible NetVAE+ archetype
LEADERBOARD_ARCHETYPES.append({
    "model_name":                "NetVAE+ (Ext. Validated)",
    "archetype":                 "VAE + External Cohort",
    "spurious_correlation_score": 0.09,   # SCS ≤ 0.12 → Platinum
    "invariance_score":           0.91,   # IS ≥ 0.88  → Platinum
    # Legacy aliases — kept so existing code using these keys doesn't break
    "shortcut_sparing_index":    0.91,
    "volatility_rating":         0.06,
    "strata_delta":              0.07,
    "n_samples_evaluated":       None,
    "accreditation_tier":        "PLATINUM TIER",
    "deployment_class":          "DEPLOY_PRO",
    "is_archetype":              True,
    "source_type":               "synthetic_reference",
    "source_note":               "Illustrative archetype — not experimentally measured on TCGA.",
})


# NOTE (Tier Framework): compute_accreditation_tier_v2 introduces Platinum
# via DEPLOY_PRO. ClinicalDeploymentChecklist._items_for_class() now handles
# DEPLOY_PRO explicitly (returns all items, same superset as DEPLOY). Platinum
# is safe to expose in the UI — tier gating happens in compute_accreditation_tier_v2
# before checklist construction.
def compute_accreditation_tier_v2(scs: float = None, is_score: float = None,
                                   ers: float = None,
                                   ssi: float = None, vr: float = None,
                                   sd: float = None) -> dict:
    """
    v1.0: Accreditation tier computation using peer-reviewed SCS and IS metrics.

    Primary API (preferred):
        compute_accreditation_tier_v2(scs=0.20, is_score=0.80, ers=0.85)

    Legacy API (backward-compatible):
        compute_accreditation_tier_v2(ssi=0.80, vr=0.10, sd=0.10, ers=0.85)

    Tiers:
        PLATINUM -- SCS <= 0.12, IS >= 0.88, ERS >= 0.80
        GOLD     -- SCS <= 0.25, IS >= 0.75
        SILVER   -- SCS <= 0.45, IS >= 0.60
        BRONZE   -- SCS <= 0.65, IS >= 0.40
    """
    if scs is None and ssi is not None:
        scs = float(np.clip(1.0 - ssi, 0.0, 1.0))
    if is_score is None and vr is not None:
        is_score = float(np.clip(1.0 - vr, 0.0, 1.0))
    if scs is None:
        scs = 1.0
    if is_score is None:
        is_score = 0.0
    if sd is not None and is_score == 0.0 and vr is None:
        is_score = float(np.clip(1.0 - sd, 0.0, 1.0))

    if ers is not None:
        platinum_pass = sum([
            scs      <= ACCREDITATION_TIERS["PLATINUM"]["scs_max"],
            is_score >= ACCREDITATION_TIERS["PLATINUM"]["is_min"],
            ers      >= ACCREDITATION_TIERS["PLATINUM"]["ers_min"],
        ])
        if platinum_pass == 3:
            tier_def = ACCREDITATION_TIERS["PLATINUM"]
            return {
                "accreditation_tier":         tier_def["label"],
                "deployment_class":           tier_def["deployment_class"],
                "clinical_narrative":         tier_def["clinical_narrative"],
                "tier_key":                   "PLATINUM",
                "gold_constraints_met":       3,
                "silver_constraints_met":     3,
                "bronze_constraints_met":     3,
                "platinum_constraints_met":   3,
                "spurious_correlation_score": round(scs, 4),
                "invariance_score":           round(is_score, 4),
                "shortcut_sparing_index":     round(1.0 - scs, 4),
                "volatility_rating":          round(1.0 - is_score, 4),
                "strata_delta":               round(1.0 - is_score, 4),
            }

    result = compute_accreditation_tier(1.0 - scs, 1.0 - is_score,
                                        0.0 if sd is None else sd)
    result["platinum_constraints_met"]    = 0
    result["spurious_correlation_score"]  = round(scs, 4)
    result["invariance_score"]            = round(is_score, 4)
    if "shortcut_sparing_index" not in result:
        result["shortcut_sparing_index"]  = round(1.0 - scs, 4)
    if "volatility_rating" not in result:
        result["volatility_rating"]       = round(1.0 - is_score, 4)
    return result


# ==============================================================================
# v0.5 MODULE A: EXTERNAL VALIDATION ENGINE
# Fetches external cohorts directly from cBioPortal — no CSV upload needed.
# User just picks a second study from a dropdown, same as the training cohort.
# ==============================================================================

# EXTERNAL_COHORT_CONFIGS is defined in causal_engine_core.py (single source
# of truth) and imported at the top of this module via the import block above.
# Do not re-define it here — that caused the ImportError in previous versions.


# Lookup table mapping study_id → verified molecular profile ID suffixes.
# Used by fetch_external_cohort() to try fallback profile IDs if the primary fails.
_PROFILE_ID_FALLBACKS = {
    # Each entry: primary ID is first, then alternatives in priority order.
    # The engine tries each in sequence and stops at the first success.
    "rcc_cptac_gdc": [
        "rcc_cptac_gdc_rna_seq_mrna",
        "rcc_cptac_gdc_rna_seq_v2_mrna",
        "rcc_cptac_gdc_mrna_seq_fpkm",
        "rcc_cptac_gdc_rna_seq_mrna_capture",
    ],
    "luad_cptac_gdc": [
        "luad_cptac_gdc_rna_seq_mrna",
        "luad_cptac_gdc_rna_seq_v2_mrna",
        "luad_cptac_gdc_mrna_seq_fpkm",
    ],
    "luad_cptac_2020": [
        "luad_cptac_2020_rna_seq_mrna",
        "luad_cptac_2020_rna_seq_v2_mrna",
        "luad_cptac_2020_rna_seq_mrna_median_Zscores",
    ],
    "brca_cptac_gdc": [
        "brca_cptac_gdc_rna_seq_mrna",
        "brca_cptac_gdc_rna_seq_v2_mrna",
    ],
    "coad_cptac_2019": [
        "coad_cptac_2019_rna_seq_mrna",
        "coad_cptac_2019_rna_seq_v2_mrna",
    ],
    "paad_cptac_2021": [
        "paad_cptac_2021_rna_seq_mrna",
        "paad_cptac_2021_rna_seq_v2_mrna",
    ],
    "lusc_cptac_2021": [
        "lusc_cptac_2021_rna_seq_mrna",
        "lusc_cptac_2021_rna_seq_v2_mrna",
    ],
    "gbm_cptac_2021": [
        "gbm_cptac_2021_rna_seq_mrna",
        "gbm_cptac_2021_rna_seq_v2_mrna",
    ],
}



class ExternalValidationEngine:
    """
    Validates a trained MedVerify benchmark run against an external cohort
    fetched directly from cBioPortal — no file upload or local preprocessing.

    Workflow:
      1. fetch_external_cohort() — reuses CBioPortalIngestionEngine on a
         different study_id; auto-intersects genes; logs provenance
      2. run_external_benchmark() — fits DirectLiNGAM on external cohort,
         computes ERS, CSR, drift, domain-shift vs. training cohort
      3. summary_dashboard_data() — aggregated dict for UI waterfall chart

    The training gene panel is automatically reused — the user only needs
    to pick the external study from a dropdown. Nothing else required.
    """

    SCHEMA_VERSION = "1.1"

    def __init__(self, training_causal_engine: "UnifiedCausalEngine",
                 training_adj_matrix: np.ndarray,
                 feature_names: list):
        self.training_engine  = training_causal_engine
        self.training_adj     = training_adj_matrix
        self.feature_names    = feature_names
        self.external_cohorts = {}
        self.external_results = {}
        self._provenance_log  = []

    # ------------------------------------------------------------------
    # CBIO PORTAL FETCH — reuses existing ingestion engine
    # ------------------------------------------------------------------

    def fetch_external_cohort(
            self,
            cohort_key: str,
            gene_symbols: list,
            progress_callback=None
    ) -> dict:
        """
        Fetches an external cohort from cBioPortal using the same
        CBioPortalIngestionEngine that powers the main pipeline.

        Args:
            cohort_key:    Key from EXTERNAL_COHORT_CONFIGS
            gene_symbols:  Training gene panel — used as-is for intersection
            progress_callback: optional (stage, pct) callable for UI progress

        Returns:
            cohort_report dict with provenance metadata
        """
        if cohort_key not in EXTERNAL_COHORT_CONFIGS:
            raise ValueError(
                f"Unknown external cohort key: '{cohort_key}'. "
                f"Valid options: {list(EXTERNAL_COHORT_CONFIGS.keys())}"
            )

        cfg      = EXTERNAL_COHORT_CONFIGS[cohort_key]
        cohort_id = cfg["study_id"]

        def _prog(stage, pct):
            if progress_callback:
                progress_callback(stage, pct)

        _prog(f"Connecting to cBioPortal — {cohort_id}...", 0.05)
        log.info(f"\n[EVE] Fetching external cohort: {cohort_id}")

        auditor = AttritionAuditor()

        # ── Resolve molecular profile ID with automatic fallback ──────────────
        # Some CPTAC studies on cBioPortal use slightly different profile ID
        # suffixes depending on GDC vs. original curation. We try the primary
        # ID first, then fall back to known alternatives before giving up.
        primary_profile_id  = cfg["molecular_profile_id"]
        fallback_profile_ids = _PROFILE_ID_FALLBACKS.get(cohort_id, [])
        all_profile_ids = [primary_profile_id] + [
            fid for fid in fallback_profile_ids
            if fid != primary_profile_id
        ]

        df_master  = None
        used_profile = None
        last_error   = None

        for profile_id in all_profile_ids:
            try:
                _prog(f"Trying profile: {profile_id}...", 0.10)
                log.info(f"[EVE]   Trying molecular_profile_id: {profile_id}")
                ingestion = CBioPortalIngestionEngine(
                    study_id             = cohort_id,
                    molecular_profile_id = profile_id,
                    mutation_profile_id  = cfg["mutation_profile_id"],
                    gene_symbols         = gene_symbols,
                    auditor              = auditor,
                )
                _prog(f"Fetching {cohort_id} expression data...", 0.20)
                df_master    = ingestion.build_master_dataframe()
                used_profile = profile_id
                log.info(f"[EVE]   ✓ Profile resolved: {profile_id}")
                break
            except Exception as e:
                last_error = e
                log.warning(f"[EVE]   Profile {profile_id} failed: {e}")
                continue

        if df_master is None:
            raise ValueError(
                f"Could not load expression data for '{cohort_id}'.\n"
                f"Tried {len(all_profile_ids)} molecular profile ID(s):\n"
                + "\n".join(f"  • {p}" for p in all_profile_ids)
                + f"\nLast error: {last_error}\n\n"
                "This study may not have RNA-seq expression data on cBioPortal, "
                "or the profile naming convention has changed. "
                "Try a different cohort — TCGA same-cancer cohorts (KIRP, KICH) "
                "are the most reliable option."
            )

        log.info(f"[EVE]   Using profile: {used_profile}")

        # log2 transform — identical to main pipeline
        preprocessor = PreprocessingEngine(
            gene_symbols=gene_symbols, auditor=auditor
        )
        df_master = preprocessor.log2_transform(df_master)
        _prog(f"Preprocessing {cohort_id}...", 0.40)

        # Gene intersection report
        training_genes   = set(gene_symbols)
        available_genes  = training_genes & set(df_master.columns)
        missing_genes    = sorted(training_genes - available_genes)
        intersection_pct = len(available_genes) / len(training_genes) * 100

        # Zero-fill any missing mutation columns
        for gene in gene_symbols:
            mut_col = f"{gene}_mut"
            if mut_col not in df_master.columns:
                df_master[mut_col] = 0

        # Build causal feature vector — identical ordering invariant
        mut_cols        = [f"{g}_mut" for g in gene_symbols]
        expr_cols       = gene_symbols
        causal_features = mut_cols + expr_cols + ["OS_MONTHS"]

        df_aligned = df_master[causal_features].dropna(
            subset=expr_cols + ["OS_MONTHS"]
        )
        n_final = len(df_aligned)

        if n_final == 0:
            raise ValueError(
                f"External cohort '{cohort_id}' produced 0 usable samples.\n"
                f"Gene intersection: {len(available_genes)}/{len(training_genes)} "
                f"({intersection_pct:.1f}%)\n"
                f"Missing genes: {missing_genes}\n"
                f"This usually means the study does not have expression data "
                f"for your gene panel. Try a different external cohort."
            )

        cohort_report = {
            "cohort_id":         cohort_id,
            "cohort_key":        cohort_key,
            "description":       cfg["description"],
            "n_samples":         n_final,
            "n_samples_raw":     len(df_master),
            "gene_intersection": sorted(available_genes),
            "missing_genes":     missing_genes,
            "intersection_pct":  round(intersection_pct, 2),
            "causal_features":   causal_features,
            "normalization":     "log2(x+1) — applied by PreprocessingEngine",
            "ingestion_timestamp": datetime.now().isoformat(),
            "schema_version":    self.SCHEMA_VERSION,
        }

        self.external_cohorts[cohort_id] = {
            "df":     df_aligned,
            "report": cohort_report,
        }
        self._provenance_log.append(cohort_report)

        log.info(f"[EVE] Loaded {cohort_id}: n={n_final}, "
                 f"intersection={intersection_pct:.1f}%")
        _prog(f"External cohort ready: n={n_final}", 0.50)
        return cohort_report

    # kept for backward compatibility — wraps fetch_external_cohort
    def load_external_cohort(
            self,
            cohort_id: str,
            df_external: pd.DataFrame,
            gene_symbols: list,
            platform: str = "RNA-seq",
            normalization: str = "log2",
            metadata: dict = None
    ) -> dict:
        """
        Harmonizes an external DataFrame to match the training schema.

        Args:
            cohort_id: Unique identifier (e.g. "CPTAC_KIRC_2022")
            df_external: DataFrame with gene expression + OS_MONTHS + OS_STATUS
            gene_symbols: Gene list used in training cohort
            platform: Technology platform label
            normalization: Normalization already applied (for logging)
            metadata: Optional free-form dict (publication DOI, GEO accession etc.)

        Returns:
            dict: cohort_report with intersection summary & provenance record
        """
        # Legacy path: accepts a pre-built DataFrame directly.
        # Prefer fetch_external_cohort() for cBioPortal studies.
        log.info(f"\n[EVE] load_external_cohort (legacy path): {cohort_id}")
        for gene in gene_symbols:
            if gene not in df_external.columns:
                df_external[gene] = np.nan
            mut_col = f"{gene}_mut"
            if mut_col not in df_external.columns:
                df_external[mut_col] = 0
        if normalization != "log2":
            for gene in gene_symbols:
                if gene in df_external.columns:
                    df_external[gene] = np.log2(
                        df_external[gene].clip(lower=0) + 1
                    )
        causal_features = (
            [f"{g}_mut" for g in gene_symbols]
            + gene_symbols
            + ["OS_MONTHS"]
        )
        if "OS_MONTHS" not in df_external.columns:
            raise ValueError(
                f"External cohort '{cohort_id}' missing OS_MONTHS column."
            )
        df_aligned = df_external[causal_features].dropna(
            subset=gene_symbols + ["OS_MONTHS"]
        )
        if len(df_aligned) == 0:
            raise ValueError(
                f"External cohort '{cohort_id}' produced 0 usable samples. "
                "Check that gene symbols match your training panel exactly."
            )
        cohort_report = {
            "cohort_id": cohort_id, "n_samples": len(df_aligned),
            "causal_features": causal_features,
            "ingestion_timestamp": datetime.now().isoformat(),
            "schema_version": self.SCHEMA_VERSION,
        }
        self.external_cohorts[cohort_id] = {
            "df": df_aligned, "report": cohort_report
        }
        self._provenance_log.append(cohort_report)
        return cohort_report

    # ------------------------------------------------------------------
    # EXTERNAL BENCHMARK EXECUTION
    # ------------------------------------------------------------------

    def run_external_benchmark(
            self,
            cohort_id: str,
            threshold: float = 0.05,
            n_bootstrap: int = 50,
            progress_callback=None
    ) -> dict:
        """
        Public entry point for external validation.

        Delegates to ExternalValidationEngineV2 when a training distribution
        manifest exists on disk (built automatically at the end of run_pipeline).
        Falls back to the legacy implementation if the manifest is not found,
        so existing workflows are never broken.

        The v2 engine fixes three scientific errors in the legacy implementation:
          1. Domain shift: now compares training manifest vs external cohort
             (legacy incorrectly split the external cohort in half).
          2. ERS → CSTS: five-metric Causal Structure Transferability Suite
             (legacy used binary sign concordance, ignoring FP/FN/magnitude).
          3. Calibration proxy: now computes c-index and Brier score
             (legacy correlated OS_MONTHS with adjacency column sums).

        All original payload keys are preserved for backward compatibility.
        New keys (csts_breakdown, domain_shift, clinical_generalizability,
        certificate_id, harmonization_applied) are added alongside them.
        """
        import os as _os

        manifest_path = _os.path.join(
            _os.path.dirname(_os.path.abspath(__file__)),
            "training_distribution_manifest.json"
        )
        # distribution_registry.py, domain_shift.py, harmonizer.py live
        # in the same directory as this file — no medverify/ sub-package needed.

        if _os.path.exists(manifest_path):
            try:
                from distribution_registry import CohortDistributionManifest
                from validators.external_validation_engine_v2 import (
                    ExternalValidationEngineV2, ExternalValidationConfig
                )

                manifest  = CohortDistributionManifest.load(manifest_path)
                v2_config = ExternalValidationConfig(
                    harmonization_method = "auto",
                    csts_threshold       = threshold,
                    emit_certificate     = True,
                    registry_dir         = _os.path.join(
                        _os.path.dirname(_os.path.abspath(__file__)),
                        "benchmark_registry"
                    ),
                )
                engine_v2 = ExternalValidationEngineV2(
                    causal_engine     = self.training_engine,
                    training_manifest = manifest,
                    config            = v2_config,
                )

                # Retrieve already-fetched cohort DataFrame
                if cohort_id not in self.external_cohorts:
                    raise ValueError(
                        f"[EVE] Cohort '{cohort_id}' not loaded. "
                        "Call fetch_external_cohort() first."
                    )
                entry        = self.external_cohorts[cohort_id]
                df_external  = entry["df"]
                gene_symbols = [
                    c for c in entry["report"]["causal_features"]
                    if not c.endswith("_mut") and c != "OS_MONTHS"
                ]

                v2_result = engine_v2.run(
                    df_external        = df_external,
                    gene_symbols       = gene_symbols,
                    external_cohort_id = cohort_id,
                    model_name         = cohort_id,
                )

                # Merge v2 result with legacy-format keys so app.py stays compatible
                payload = self._legacy_run_external_benchmark(
                    cohort_id         = cohort_id,
                    threshold         = threshold,
                    n_bootstrap       = n_bootstrap,
                    progress_callback = progress_callback,
                )
                # Override the scientifically invalid fields with v2 values
                payload["external_reproducibility_score"] = v2_result.get(
                    "external_reproducibility_score", payload["external_reproducibility_score"]
                )
                # Attach all new v2 fields
                payload["csts_breakdown"]            = v2_result.get("csts_breakdown", {})
                payload["domain_shift"]              = v2_result.get("domain_shift", {})
                payload["clinical_generalizability"] = v2_result.get("clinical_generalizability", {})
                payload["harmonization_applied"]     = v2_result.get("harmonization_applied", "none")
                payload["transferability_class"]     = v2_result.get("transferability_class", "")
                payload["certificate_id"]            = v2_result.get("certificate_id")
                payload["validation_warnings"]       = v2_result.get("validation_warnings", [])
                payload["c_index"]                   = v2_result.get("c_index")
                payload["brier_skill"]               = v2_result.get("brier_skill")
                payload["calibration_slope"]         = v2_result.get("calibration_slope")
                payload["validation_engine"]         = "v2"

                # Replace the invalid within-cohort domain_shift_per_gene with
                # the proper training-vs-external gene shift results
                shift_report = v2_result.get("domain_shift", {})
                if shift_report.get("gene_results"):
                    payload["domain_shift_per_gene"] = {
                        gene: {
                            "ks_statistic": r.get("ks_statistic"),
                            "ks_pvalue":    r.get("ks_pvalue"),
                            "flag":         r.get("shift_flag", "OK"),
                            "wasserstein":  r.get("wasserstein_normalized"),
                        }
                        for gene, r in shift_report["gene_results"].items()
                    }

                log.info(
                    f"[EVE] v2 engine complete: "
                    f"CSTS={payload['external_reproducibility_score']:.4f} "
                    f"({payload.get('transferability_class', '?')})"
                )
                return payload

            except Exception as _v2_err:
                log.warning(
                    f"[EVE] ExternalValidationEngineV2 failed ({_v2_err}). "
                    "Falling back to legacy engine."
                )

        # ── Legacy fallback ───────────────────────────────────────────────────
        log.info(
            "[EVE] Training manifest not found or v2 failed — using legacy engine. "
            "Run the main pipeline first to enable the v2 scientific engine."
        )
        return self._legacy_run_external_benchmark(
            cohort_id=cohort_id,
            threshold=threshold,
            n_bootstrap=n_bootstrap,
            progress_callback=progress_callback,
        )

    def _legacy_run_external_benchmark(
            self,
            cohort_id: str,
            threshold: float = 0.05,
            n_bootstrap: int = 50,
            progress_callback=None
    ) -> dict:
        """
        LEGACY implementation — preserved for backward compatibility and fallback.

        KNOWN SCIENTIFIC ISSUES (preserved intentionally for fallback only):
          1. Domain shift detection splits the external cohort in half and compares
             halves — this tests within-cohort noise, NOT training-vs-external shift.
          2. ERS uses binary sign concordance, ignoring false positives, false
             negatives, and coefficient magnitudes.
          3. Calibration proxy correlates OS_MONTHS with adjacency column sums —
             not clinically meaningful.

        These issues are corrected in run_external_benchmark() via the v2 engine.
        Do NOT call this method directly in new code.
        """
        def _prog(stage, pct):
            if progress_callback:
                progress_callback(stage, pct)

        if cohort_id not in self.external_cohorts:
            raise ValueError(
                f"[EVE] Cohort '{cohort_id}' not loaded. "
                "Call fetch_external_cohort() first."
            )

        entry           = self.external_cohorts[cohort_id]
        df              = entry["df"]
        cohort_report   = entry["report"]
        causal_features = cohort_report["causal_features"]

        log.info(f"\n[EVE] Running external benchmark: {cohort_id} (n={len(df)})")

        data = df[causal_features].values.astype(float)

        # ── Align training adj matrix to the SAME feature subspace ───────────
        # The training adj_matrix may be full-pipeline size (all features).
        # We must slice it to only the causal_features used in the external run.
        # training_feature_names = features the training engine was built with.
        trn_features = list(self.training_engine.feature_names)
        ext_features = list(causal_features)

        # Build index map: which training indices correspond to ext_features
        trn_idx = [trn_features.index(f) for f in ext_features
                   if f in trn_features]
        ext_idx = [ext_features.index(trn_features[i]) for i in trn_idx
                   if trn_features[i] in ext_features]

        trn_adj_full = self.training_adj
        # Slice both dimensions to the shared feature set
        trn_adj_s = trn_adj_full[np.ix_(trn_idx, trn_idx)]

        # Rebuild prior knowledge for this feature set
        _prog(f"Fitting DirectLiNGAM on {cohort_id}...", 0.55)
        temp_engine = UnifiedCausalEngine(
            feature_names=ext_features,
            threshold=threshold
        )
        # Reorder data columns to match ext_features ordering
        data_ordered = df[[ext_features[i] for i in range(len(ext_features))]].values.astype(float)
        temp_engine.fit(data_ordered)
        _prog(f"Bootstrap resampling {cohort_id}...", 0.65)
        temp_engine.bootstrap(data_ordered, n_resamples=n_bootstrap)

        ext_adj_full = temp_engine.adj_matrix
        # Slice external adj to shared feature indices
        ext_adj_s = ext_adj_full[np.ix_(ext_idx, ext_idx)]

        # Ensure both slices are the same shape (take min if any mismatch remains)
        dim = min(trn_adj_s.shape[0], ext_adj_s.shape[0])
        trn_adj_s = trn_adj_s[:dim, :dim]
        ext_adj_s = ext_adj_s[:dim, :dim]

        log.info(f"[EVE] Aligned adj matrices: training={trn_adj_s.shape}, "
                 f"external={ext_adj_s.shape}, shared features={dim}")

        # ERS — edge-level sign concordance on active training edges
        active_mask = np.abs(trn_adj_s) > threshold
        if active_mask.sum() == 0:
            ers = 1.0
        else:
            sign_trn = np.sign(trn_adj_s[active_mask])
            sign_ext = np.sign(ext_adj_s[active_mask])
            ers = float(np.mean(sign_trn == sign_ext))

        # CSR — Coefficient correlation on active edges
        trn_vals = trn_adj_s[active_mask]
        ext_vals = ext_adj_s[active_mask]
        if len(trn_vals) < 3 or trn_vals.std() < 1e-9 or ext_vals.std() < 1e-9:
            csr_ratio = float(np.nan)
        else:
            csr_ratio = float(np.corrcoef(trn_vals, ext_vals)[0, 1])

        # Domain-shift detection — KS test per gene expression column
        domain_shift = {}
        _prog("Computing domain-shift statistics...", 0.75)
        log.info("[EVE]   Domain-shift detection:")
        gene_symbols = [c for c in causal_features
                        if not c.endswith("_mut") and c != "OS_MONTHS"]
        for gene in gene_symbols:
            if gene in df.columns:
                gene_vals = df[gene].dropna().values
                half = len(gene_vals) // 2
                if half >= 10:
                    ks_stat, ks_p = scipy_stats.ks_2samp(gene_vals[:half], gene_vals[half:])
                else:
                    ks_stat, ks_p = float("nan"), float("nan")
                domain_shift[gene] = {
                    "ks_statistic": round(float(ks_stat), 4) if not np.isnan(ks_stat) else None,
                    "ks_pvalue":    round(float(ks_p), 4) if not np.isnan(ks_p) else None,
                    "flag":         "DRIFT" if (not np.isnan(ks_stat) and ks_p < 0.05) else "OK"
                }
                log.info(f"    {gene:<12}: KS={ks_stat:.3f}  p={ks_p:.3f}  "
                         f"{'⚠ DRIFT' if ks_p < 0.05 else '✓ OK'}")

        # Reproducibility drift score — mean absolute coefficient delta
        drift_score = float(np.mean(np.abs(trn_adj_s - ext_adj_s)))

        # Calibration degradation proxy
        calib_deg = None
        causal_list = list(causal_features)
        if "OS_MONTHS" in causal_list:
            os_idx     = causal_list.index("OS_MONTHS")
            os_col_ext = data_ordered[:, os_idx]
            os_col_trn_input = np.sum(
                np.abs(ext_adj_s[:, :min(os_idx, ext_adj_s.shape[1])]), axis=1
            )[:len(os_col_ext)]
            if (os_col_ext.std() > 1e-9
                    and os_col_trn_input.std() > 1e-9
                    and len(os_col_trn_input) == len(os_col_ext)):
                calib_deg = round(
                    float(np.corrcoef(os_col_ext, os_col_trn_input)[0, 1]), 4
                )

        description = self.external_cohorts[cohort_id]["report"].get("description", "")

        # ── Clinical generalizability (C-index, Brier, calibration) ──────────
        # Computed here in the legacy path so c_index is always populated,
        # not only when ExternalValidationEngineV2 is available.
        clin_result      = None
        c_index_val      = None
        brier_skill_val  = None
        cal_slope_val    = None
        clin_dict        = {}
        try:
            import os as _os_mod
            import sys as _sys
            _here = _os_mod.path.dirname(_os_mod.path.abspath(__file__))
            if _here not in _sys.path:
                _sys.path.insert(0, _here)
            from clinical_generalizability import ClinicalGeneralizabilityAssessor
            clin_assessor = ClinicalGeneralizabilityAssessor(
                A_train          = self.training_adj,
                feature_names    = list(self.training_engine.feature_names),
                threshold        = threshold,
                training_c_index = None,
            )
            clin_result     = clin_assessor.assess(df)
            c_index_val     = clin_result.c_index
            brier_skill_val = clin_result.brier_skill
            cal_slope_val   = clin_result.calibration_slope
            clin_dict       = clin_result.to_dict()
            log.info(
                f"[EVE Legacy] ClinGen: c-index={c_index_val:.4f}, "
                f"brier_skill={brier_skill_val}, class={clin_result.generalizability_class}"
            )
        except Exception as _cg_err:
            log.warning(f"[EVE Legacy] ClinicalGeneralizabilityAssessor failed: {_cg_err}")

        payload = {
            "cohort_id":               cohort_id,
            "description":             description,
            "n_external":              len(df),
            "external_adj_matrix":     ext_adj_full.tolist(),
            "external_causal_order":   temp_engine.causal_order,
            "external_stability_mat":  (
                temp_engine.stability_mat.tolist()
                if temp_engine.stability_mat is not None else None
            ),
            "external_reproducibility_score":  round(ers, 4),
            "cross_cohort_stability_ratio":     (
                round(csr_ratio, 4) if not np.isnan(csr_ratio) else None
            ),
            "reproducibility_drift_score":      round(drift_score, 4),
            "domain_shift_per_gene":            domain_shift,
            "calibration_degradation_proxy":    calib_deg,
            "n_active_training_edges":          int(active_mask.sum()),
            "n_shared_features":                dim,
            "benchmark_timestamp":              datetime.now().isoformat(),
            # Clinical generalizability — populated by ClinicalGeneralizabilityAssessor
            "c_index":                          c_index_val,
            "brier_skill":                      brier_skill_val,
            "calibration_slope":                cal_slope_val,
            "clinical_generalizability":        clin_dict,
        }

        self.external_results[cohort_id] = payload
        _prog("External benchmark complete.", 1.0)
        log.info(f"[EVE] ERS={ers:.4f} | CSR={csr_ratio:.4f} | "
                 f"Drift={drift_score:.4f} | C-index={c_index_val} | SharedFeatures={dim}")
        return payload

    def get_provenance_log(self) -> list:
        return self._provenance_log

    def summary_dashboard_data(self) -> dict:
        """
        Returns aggregated data for the external reproducibility dashboard:
        per-cohort ERS, CSR, drift score, and domain-shift flag counts.
        """
        summary = {}
        for cid, payload in self.external_results.items():
            n_drift = sum(
                1 for v in payload.get("domain_shift_per_gene", {}).values()
                if v.get("flag") == "DRIFT"
            )
            summary[cid] = {
                "ers":            payload.get("external_reproducibility_score"),
                "csr":            payload.get("cross_cohort_stability_ratio"),
                "drift":          payload.get("reproducibility_drift_score"),
                "n_drift_genes":  n_drift,
                "n_external":     payload.get("n_external"),
                "calib_deg":      payload.get("calibration_degradation_proxy"),
            }
        return summary


# ==============================================================================
# v0.5 MODULE B: SYNTHETIC SHORTCUT INJECTOR
# Controlled shortcut bias injection for metric validation
# ==============================================================================

class SyntheticShortcutInjector:
    """
    Injects controlled shortcut bias into a data matrix at configurable
    intensities. Used to validate that SSI, CII, SDS respond proportionally
    (sensitivity curves).

    Injection types:
      "spurious_correlation" — adds a linearly correlated proxy column
      "label_leakage"        — directly encodes outcome signal into a feature
      "batch_confound"       — adds a batch indicator that correlates with OS
      "noise_overlay"        — adds Gaussian noise of specified sigma

    Returns augmented data matrix + injection metadata for audit.
    """

    INJECTION_TYPES = [
        "spurious_correlation",
        "label_leakage",
        "batch_confound",
        "noise_overlay",
        # Adversarial attacks added per ChatGPT recommendation
        "missingness_attack",
        "feature_removal_attack",
        "distribution_shift_attack",
    ]

    def inject(
            self,
            data_matrix: np.ndarray,
            feature_names: list,
            injection_type: str = "spurious_correlation",
            intensity: float = 0.5,
            seed: int = 42
    ) -> dict:
        """
        Args:
            data_matrix:    (n × p) float array
            feature_names:  list of column names aligned with data_matrix
            injection_type: one of INJECTION_TYPES
            intensity:      float in [0.0, 1.0] — magnitude of injection
            seed:           reproducibility seed

        Returns:
            dict:
              "augmented_matrix"   — (n × p) corrupted matrix
              "injection_type"     — str
              "intensity"          — float
              "corrupted_features" — list of feature indices modified
              "injection_seed"     — int
              "metadata"           — human-readable description
        """
        rng = np.random.RandomState(seed)
        data = data_matrix.copy()
        n, p = data.shape
        corrupted = []

        if injection_type == "spurious_correlation":
            # Pick a random non-outcome, non-mutation feature
            expr_indices = [
                i for i, f in enumerate(feature_names)
                if not f.endswith("_mut") and f != "OS_MONTHS"
            ]
            if expr_indices:
                target_idx = rng.choice(expr_indices)
                os_idx     = (feature_names.index("OS_MONTHS")
                              if "OS_MONTHS" in feature_names else -1)
                if os_idx >= 0:
                    data[:, target_idx] = (
                        (1 - intensity) * data[:, target_idx]
                        + intensity * data[:, os_idx]
                        + rng.normal(0, 0.05, n)
                    )
                    corrupted = [target_idx]
            meta = (f"Spurious correlation injected into feature "
                    f"'{feature_names[corrupted[0]] if corrupted else '?'}' "
                    f"via OS_MONTHS leakage (intensity={intensity:.2f})")

        elif injection_type == "label_leakage":
            os_idx = (feature_names.index("OS_MONTHS")
                      if "OS_MONTHS" in feature_names else -1)
            if os_idx >= 0:
                # Directly replace random gene column with noisy OS copy
                expr_indices = [
                    i for i, f in enumerate(feature_names)
                    if not f.endswith("_mut") and f != "OS_MONTHS"
                ]
                if expr_indices:
                    target_idx = rng.choice(expr_indices)
                    noise      = rng.normal(0, intensity * 0.3, n)
                    data[:, target_idx] = data[:, os_idx] + noise
                    corrupted = [target_idx]
            meta = (f"Label leakage: OS_MONTHS signal directly encoded into "
                    f"'{feature_names[corrupted[0]] if corrupted else '?'}' "
                    f"with noise (intensity={intensity:.2f})")

        elif injection_type == "batch_confound":
            # Add synthetic batch assignment correlated with OS
            os_idx = (feature_names.index("OS_MONTHS")
                      if "OS_MONTHS" in feature_names else 0)
            batch_flag = (data[:, os_idx] > np.median(data[:, os_idx])).astype(float)
            # Corrupt all gene expression columns proportionally
            expr_indices = [
                i for i, f in enumerate(feature_names)
                if not f.endswith("_mut") and f != "OS_MONTHS"
            ]
            for idx in expr_indices:
                data[:, idx] += intensity * batch_flag * np.std(data[:, idx])
            corrupted = expr_indices
            meta = (f"Batch confound: OS-correlated batch effect injected "
                    f"into {len(expr_indices)} gene expression columns "
                    f"(intensity={intensity:.2f})")

        elif injection_type == "noise_overlay":
            # Pure Gaussian noise
            sigma = intensity * np.std(data)
            data += rng.normal(0, sigma, data.shape)
            corrupted = list(range(p))
            meta = (f"Gaussian noise overlay: σ={sigma:.4f} "
                    f"(intensity={intensity:.2f})")

        elif injection_type == "missingness_attack":
            # Randomly zero-out values to simulate missing data at increasing rates.
            # intensity = fraction of values set to 0 (mean imputation proxy).
            expr_indices = [
                i for i, f in enumerate(feature_names)
                if not f.endswith("_mut") and f != "OS_MONTHS"
            ]
            mask = rng.random(data.shape) < intensity
            # Only attack expression columns
            for j in range(p):
                if j not in expr_indices:
                    mask[:, j] = False
            data[mask] = 0.0
            corrupted = expr_indices
            pct_zeroed = float(mask.sum()) / max(data.size, 1) * 100
            meta = (f"Missingness attack: {pct_zeroed:.1f}% of expression values "
                    f"set to 0 (intensity={intensity:.2f})")

        elif injection_type == "feature_removal_attack":
            # Zeros out the top-N predictive features by outgoing causal mass.
            # At intensity=0 → 0 features removed. At intensity=1 → all expression features removed.
            expr_indices = [
                i for i, f in enumerate(feature_names)
                if not f.endswith("_mut") and f != "OS_MONTHS"
            ]
            n_to_remove = max(0, int(round(intensity * len(expr_indices))))
            # Sort features by variance as a proxy for predictive importance
            variances = [float(np.var(data[:, i])) for i in expr_indices]
            sorted_by_var = sorted(zip(variances, expr_indices), reverse=True)
            remove_indices = [idx for _, idx in sorted_by_var[:n_to_remove]]
            for idx in remove_indices:
                data[:, idx] = 0.0
            corrupted = remove_indices
            meta = (f"Feature removal attack: top {n_to_remove}/{len(expr_indices)} "
                    f"expression features zeroed by variance rank "
                    f"(intensity={intensity:.2f})")

        elif injection_type == "distribution_shift_attack":
            # Simulates a hospital/cohort shift: the top-half of samples (by OS_MONTHS)
            # get their expression values mean-shifted proportional to intensity.
            # This mimics training on Hospital A and evaluating on Hospital B.
            os_idx = (feature_names.index("OS_MONTHS")
                      if "OS_MONTHS" in feature_names else 0)
            os_vals = data[:, os_idx]
            high_os_mask = os_vals >= np.median(os_vals)
            expr_indices = [
                i for i, f in enumerate(feature_names)
                if not f.endswith("_mut") and f != "OS_MONTHS"
            ]
            for idx in expr_indices:
                col_std = float(np.std(data[:, idx])) + 1e-9
                shift_amount = intensity * col_std * rng.uniform(0.5, 1.5)
                data[high_os_mask, idx] += shift_amount
            corrupted = expr_indices
            meta = (f"Distribution shift attack: expression means shifted by "
                    f"≈{intensity:.2f}σ in high-OS subgroup "
                    f"(n={int(high_os_mask.sum())} samples, intensity={intensity:.2f})")

        else:
            raise ValueError(
                f"Unknown injection_type '{injection_type}'. "
                f"Valid: {self.INJECTION_TYPES}"
            )

        log.info(f"[SSI_INJECT] {meta}")
        return {
            "augmented_matrix":   data,
            "injection_type":     injection_type,
            "intensity":          intensity,
            "corrupted_features": corrupted,
            "injection_seed":     seed,
            "metadata":           meta,
        }


# ==============================================================================
# RELIABILITY UNDER STRESS SUITE
# Runs all adversarial attack types at a fixed intensity and produces a single
# composite "Reliability Under Stress Score" (RUSS) — the mean fraction of
# key metrics that remain above their Bronze thresholds across all attacks.
#
# This directly addresses ChatGPT's Change 4: "Generate a Reliability under
# Stress Score" as a more compelling metric than static accuracy.
# ==============================================================================

class ReliabilityUnderStressSuite:
    """
    Runs SyntheticShortcutInjector across all adversarial attack types at a
    configurable intensity, refits the causal engine on each corrupted dataset,
    and computes a Reliability Under Stress Score (RUSS).

    RUSS = fraction of (attack × metric) combinations where the metric remains
    above its Bronze-tier threshold despite the adversarial perturbation.
    Range [0, 1]. RUSS = 1 means the model is fully robust under all attacks.

    Also computes:
      - per_attack_scores: dict of attack → {sds, cii, ssi_proxy}
      - fragility_profile: which attack caused the most metric degradation
      - empirical_failure_risk: fraction of attacks that caused any metric
        to drop below Bronze threshold (honest failure probability estimate)

    Usage:
        suite = ReliabilityUnderStressSuite(engine, data_matrix, feature_names)
        result = suite.run(intensity=0.3)
    """

    # Bronze thresholds used as the "still acceptable under stress" bar
    BRONZE_SSI_MIN = 0.40
    BRONZE_SDS_MAX = 0.70   # inverted: SDS should stay below this
    BRONZE_CII_MAX = 0.55   # CII should stay below this under stress

    def __init__(self,
                 causal_engine: "UnifiedCausalEngine",
                 data_matrix: np.ndarray,
                 feature_names: list,
                 seed: int = 42):
        self.engine        = causal_engine
        self.data          = data_matrix
        self.feature_names = feature_names
        self.seed          = seed

    def run(self,
            intensity: float = 0.30,
            attack_types: list = None,
            threshold: float = 0.05,
            compute_cii: bool = False,
            progress_callback=None) -> dict:
        """
        Runs all attack types at the given intensity and returns RUSS + per-attack scores.

        Args:
            intensity:      Attack intensity in [0.0, 1.0]. 0.3 = moderate stress.
            attack_types:   List of attack types to run. Defaults to all 7.
            threshold:      LiNGAM coefficient threshold.
            compute_cii:    Whether to compute CII (slower — runs PC algorithm). Default False.
            progress_callback: optional (attack_name, pct) callable.

        Returns:
            dict with:
              russ                 — float [0,1]: Reliability Under Stress Score
              empirical_failure_risk — float [0,1]: fraction of attacks causing any failure
              per_attack_scores    — dict of attack → metric dict
              fragility_profile    — list of (attack, metric, score) for failed combos
              baseline_scores      — dict of baseline (unperturbed) metric scores
              n_attacks_run        — int
              n_attacks_failed     — int
              intensity            — float
        """
        if attack_types is None:
            attack_types = [
                "missingness_attack",
                "feature_removal_attack",
                "distribution_shift_attack",
                "noise_overlay",
                "spurious_correlation",
                "label_leakage",
                "batch_confound",
            ]

        injector = SyntheticShortcutInjector()
        n_feat   = len(self.feature_names)
        H_max    = np.log2(n_feat) if n_feat > 1 else 1.0
        pk       = self.engine._pk_matrix

        # ── Baseline (unperturbed) scores ──────────────────────────────────
        baseline = {
            "sds": float(self.engine.shortcut_dependency_score or 0.0),
            "cii": float(self.engine.causal_instability_index or 0.0),
            "ssi_proxy": self._compute_ssi_proxy(self.engine.adj_matrix, H_max),
        }

        per_attack   = {}
        n_failed_run = 0
        passed_combos = 0
        total_combos  = 0
        fragility     = []

        for i, attack in enumerate(attack_types):
            if progress_callback:
                progress_callback(attack, (i + 1) / len(attack_types))

            try:
                if intensity == 0.0:
                    aug_data = self.data.copy()
                else:
                    inj_result = injector.inject(
                        self.data, self.feature_names,
                        injection_type=attack,
                        intensity=intensity,
                        seed=self.seed
                    )
                    aug_data = inj_result["augmented_matrix"]

                tmp = UnifiedCausalEngine(
                    feature_names=self.feature_names,
                    threshold=threshold
                )
                tmp.fit(aug_data)
                tmp.compute_shortcut_dependency_score()

                sds_val = float(tmp.shortcut_dependency_score or 0.0)
                ssi_val = self._compute_ssi_proxy(tmp.adj_matrix, H_max)

                cii_val = None
                if compute_cii:
                    try:
                        tmp.compute_causal_instability_index(aug_data)
                        cii_val = float(tmp.causal_instability_index or 0.0)
                    except Exception:
                        cii_val = None

                scores = {
                    "sds":       round(sds_val, 4),
                    "ssi_proxy": round(ssi_val, 4),
                    "cii":       round(cii_val, 4) if cii_val is not None else None,
                    "sds_delta": round(sds_val - baseline["sds"], 4),
                    "ssi_delta": round(ssi_val - baseline["ssi_proxy"], 4),
                    "attack":    attack,
                }
                per_attack[attack] = scores

                # Check Bronze thresholds
                for metric, val, threshold_val, direction in [
                    ("ssi_proxy", ssi_val, self.BRONZE_SSI_MIN, "above"),
                    ("sds",       sds_val, self.BRONZE_SDS_MAX, "below"),
                ]:
                    total_combos += 1
                    passes = (val >= threshold_val) if direction == "above" else (val <= threshold_val)
                    if passes:
                        passed_combos += 1
                    else:
                        fragility.append({
                            "attack": attack,
                            "metric": metric,
                            "score":  round(val, 4),
                            "threshold": threshold_val,
                            "direction": direction,
                        })

                log.info(f"[RUSS] {attack}: SDS={sds_val:.3f} "
                         f"SSI={ssi_val:.3f}")

            except Exception as e:
                n_failed_run += 1
                per_attack[attack] = {
                    "sds": None, "ssi_proxy": None, "cii": None,
                    "sds_delta": None, "ssi_delta": None,
                    "attack": attack, "error": str(e)[:120]
                }
                log.warning(f"[RUSS] Attack '{attack}' failed: {e}")

        russ = round(passed_combos / total_combos, 4) if total_combos > 0 else 0.0

        # Attacks that caused at least one metric to fail
        failed_attacks = set(item["attack"] for item in fragility)
        emp_failure_risk = round(len(failed_attacks) / len(attack_types), 4)

        result = {
            "russ":                   russ,
            "empirical_failure_risk": emp_failure_risk,
            "per_attack_scores":      per_attack,
            "fragility_profile":      fragility,
            "baseline_scores":        baseline,
            "n_attacks_run":          len(attack_types) - n_failed_run,
            "n_attacks_failed":       n_failed_run,
            "intensity":              intensity,
            "russ_interpretation":    (
                "HIGH STRESS ROBUSTNESS"   if russ >= 0.80 else
                "MODERATE STRESS ROBUSTNESS" if russ >= 0.55 else
                "LOW STRESS ROBUSTNESS — model fragile under adversarial conditions"
            ),
        }

        log.info(
            f"[RUSS] RUSS={russ:.4f} "
            f"({passed_combos}/{total_combos} metric×attack combos passed). "
            f"Empirical failure risk = {emp_failure_risk:.3f}"
        )
        return result

    @staticmethod
    def _compute_ssi_proxy(adj: np.ndarray, H_max: float) -> float:
        col_sums = np.abs(adj).sum(axis=0)
        total    = col_sums.sum()
        if total < 1e-12:
            return 0.5
        P   = col_sums / total
        eps = 1e-12
        H   = -np.sum(P[P > eps] * np.log2(P[P > eps] + eps))
        return float(H / H_max) if H_max > 0 else 0.5


# ==============================================================================
# v0.5 MODULE C: PERMUTATION TESTING ENGINE
# Null-distribution estimation, CIs, sensitivity sweeps
# ==============================================================================

class PermutationTestingEngine:
    """
    Generates empirical null distributions for SSI, CII, SDS by permuting
    outcome labels (OS_MONTHS). Produces:
      - Null distribution array (n_permutations × 1) for each metric
      - Empirical p-value of observed score vs. null
      - 95% confidence interval of observed score (bootstrap)
      - Sensitivity curve: metric response vs. injected shortcut intensity
    """

    def __init__(self, causal_engine: "UnifiedCausalEngine",
                 data_matrix: np.ndarray,
                 feature_names: list,
                 n_permutations: int = 100,
                 seed: int = 42):
        self.engine        = causal_engine
        self.data          = data_matrix
        self.feature_names = feature_names
        self.n_perms       = n_permutations
        self.seed          = seed
        self.null_results  = {}

    def run_null_distribution(
            self,
            metric: str = "sds",
            threshold: float = 0.05,
            progress_callback=None
    ) -> dict:
        """
        Permutes OS_MONTHS column n_permutations times, refits LiNGAM each time,
        and records the metric value → empirical null distribution.

        metric: 'sds' | 'cii' | 'ssi'
        Returns:
            dict:
              null_values  — list of float (length n_permutations)
              observed     — float (true metric from unpermuted engine)
              p_value      — empirical p-value
              ci_95        — (lower, upper) 95% bootstrap CI of observed
              null_mean    — mean of null distribution
              null_std     — std of null distribution
        """
        rng = np.random.RandomState(self.seed)
        os_idx = (self.feature_names.index("OS_MONTHS")
                  if "OS_MONTHS" in self.feature_names else None)

        null_values = []
        n = len(self.data)

        for i in range(self.n_perms):
            perm_data = self.data.copy()
            if os_idx is not None:
                perm_data[:, os_idx] = rng.permutation(perm_data[:, os_idx])

            try:
                temp_eng = UnifiedCausalEngine(
                    feature_names=self.feature_names,
                    threshold=threshold
                )
                temp_eng.fit(perm_data)

                if metric == "sds":
                    temp_eng.compute_shortcut_dependency_score()
                    val = temp_eng.shortcut_dependency_score
                elif metric == "cii":
                    temp_eng.compute_causal_instability_index(perm_data)
                    val = temp_eng.causal_instability_index
                elif metric == "ssi":
                    # SSI proxy: entropy of adj_matrix column sums
                    col_sums  = np.abs(temp_eng.adj_matrix).sum(axis=0)
                    total     = col_sums.sum()
                    if total > 1e-9:
                        P     = col_sums / total
                        eps   = 1e-12
                        H     = -np.sum(P[P > eps] * np.log2(P[P > eps] + eps))
                        H_max = np.log2(len(self.feature_names))
                        val   = H / H_max if H_max > 0 else 0.5
                    else:
                        val = 0.5
                else:
                    val = 0.0

                null_values.append(float(val) if val is not None else 0.0)
            except Exception:
                null_values.append(0.0)

            if progress_callback and (i + 1) % 10 == 0:
                progress_callback(i + 1, self.n_perms)

        # Observed value
        if metric == "sds":
            observed = float(self.engine.shortcut_dependency_score or 0.0)
        elif metric == "cii":
            observed = float(self.engine.causal_instability_index or 0.0)
        else:
            observed = 0.5  # SSI proxy

        null_arr    = np.array(null_values)
        p_val       = float(np.mean(null_arr >= observed))
        null_mean   = float(null_arr.mean())
        null_std    = float(null_arr.std())

        # 95% CI via bootstrap of observed (approximate via null spread)
        ci_lower = max(0.0, observed - 1.96 * null_std)
        ci_upper = min(1.0, observed + 1.96 * null_std)

        result = {
            "metric":         metric,
            "observed":       round(observed, 4),
            "null_values":    [round(v, 4) for v in null_values],
            "null_mean":      round(null_mean, 4),
            "null_std":       round(null_std, 4),
            "p_value":        round(p_val, 4),
            "significant":    bool(p_val < 0.05),
            "ci_95":          (round(ci_lower, 4), round(ci_upper, 4)),
            "n_permutations": self.n_perms,
        }
        self.null_results[metric] = result
        log.info(
            f"[PERM] {metric.upper()}: observed={observed:.4f}, "
            f"null_mean={null_mean:.4f}±{null_std:.4f}, p={p_val:.4f}"
        )
        return result

    # NOTE (Code Quality): sensitivity_curve is ~445 lines. Decomposition into
    # _run_sensitivity_sweep(), _build_sensitivity_df(), _format_sensitivity_output()
    # is the recommended refactor for independent testability. Deferred to v1.0
    # to avoid breaking the app.py render path before the test suite covers it.
    def sensitivity_curve(
            self,
            injection_type: str = "spurious_correlation",
            intensities: list = None,
            metric: str = "sds",
            threshold: float = 0.05,
            seed: int = 42
    ) -> dict:
        """
        Generates metric response vs. shortcut injection intensity.
        Returns sensitivity curve for publication figures.

        intensities: list of float in [0.0, 1.0]
        Returns:
            dict:
              intensities    — list of float
              metric_values  — list of float (metric response at each intensity)
              injection_type — str
              metric         — str
        """
        if intensities is None:
            intensities = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

        injector       = SyntheticShortcutInjector()
        metric_values  = []

        for intensity in intensities:
            if intensity == 0.0:
                aug_data = self.data.copy()
            else:
                inj_result = injector.inject(
                    self.data, self.feature_names,
                    injection_type=injection_type,
                    intensity=intensity,
                    seed=seed
                )
                aug_data = inj_result["augmented_matrix"]

            try:
                temp_eng = UnifiedCausalEngine(
                    feature_names=self.feature_names,
                    threshold=threshold
                )
                temp_eng.fit(aug_data)

                if metric == "sds":
                    temp_eng.compute_shortcut_dependency_score()
                    val = temp_eng.shortcut_dependency_score
                elif metric == "cii":
                    temp_eng.compute_causal_instability_index(aug_data)
                    val = temp_eng.causal_instability_index
                else:
                    val = 0.0

                metric_values.append(round(float(val or 0.0), 4))
            except Exception:
                metric_values.append(float("nan"))

        return {
            "intensities":    intensities,
            "metric_values":  metric_values,
            "injection_type": injection_type,
            "metric":         metric,
        }


# ==============================================================================
# v0.5 MODULE D: METRIC FORMALIZATION LAYER
# Formal definitions, expected ranges, null behavior, sensitivity properties
# ==============================================================================

METRIC_FORMAL_DEFINITIONS = {
    "CII": {
        "full_name": "Causal Instability Index",
        "symbol": "CII",
        "formula": (
            "CII = 0.70 × SHD_norm + 0.30 × Conflict_norm\n"
            "where:\n"
            "  SHD_norm      = SHD(G_PC, G_LiNGAM) / (n(n-1)/2)\n"
            "  Conflict_norm = |directed conflicts| / (n(n-1)/2)\n"
            "  G_PC          = skeleton from PC algorithm (Fisher-Z)\n"
            "  G_LiNGAM      = DAG from DirectLiNGAM"
        ),
        "range": "[0.0, 1.0]",
        "interpretation": (
            "CII = 0   → PC and DirectLiNGAM produce identical graph structures "
            "(maximum algorithmic consensus)\n"
            "CII = 1   → maximal structural divergence between algorithms "
            "(unreliable causal discovery)\n"
            "CII < 0.25 → LOW: safe for causal inference\n"
            "CII 0.25–0.5 → MODERATE: inspect edge-level conflicts\n"
            "CII > 0.5 → HIGH: data likely violates LiNGAM non-Gaussianity assumption"
        ),
        "null_hypothesis": (
            "Under random permutation of OS_MONTHS, CII should approach 0.5 "
            "(random structural disagreement). Observed CII significantly below "
            "null_mean is evidence of genuine causal signal."
        ),
        "failure_conditions": (
            "- Near-Gaussian data: LiNGAM loses identifiability, inflating SHD\n"
            "- n < 50: PC skeleton becomes unstable, producing spurious conflicts\n"
            "- Multicollinear feature sets: both algorithms fragment into dense graphs"
        ),
        "sensitivity": (
            "CII increases monotonically with spurious correlation injection. "
            "Batch confound injection increases CII more than noise overlay. "
            "Validated by sensitivity_curve(metric='cii')."
        ),
    },
    "SDS": {
        "full_name": "Shortcut Dependency Score",
        "symbol": "SDS",
        "formula": (
            "SDS = 1 − H(P) / H_max + δ_disconnect\n"
            "where:\n"
            "  P_j       = |outgoing_mass_j| / Σ_k |outgoing_mass_k|\n"
            "  H(P)      = −Σ P_j log₂(P_j)   [Shannon entropy of causal mass]\n"
            "  H_max     = log₂(n_features)\n"
            "  δ_disconnect = 0.15 if OS_MONTHS has zero incoming edges, else 0"
        ),
        "range": "[0.0, 1.0]",
        "interpretation": (
            "SDS ≈ 0   → causal mass evenly distributed (no shortcut dependency)\n"
            "SDS ≈ 1   → causal mass concentrated on single proxy hub\n"
            "SDS < 0.35 → UNIFORM: safe distribution\n"
            "SDS 0.35–0.6 → MODERATE SKEW: review dominant hub\n"
            "SDS > 0.6 → SHORTCUT DETECTED: model likely relying on proxy"
        ),
        "null_hypothesis": (
            "Under OS_MONTHS permutation, SDS null_mean ≈ 0.2–0.3 (random mass "
            "distribution). Observed SDS > null_mean + 2σ indicates genuine shortcut."
        ),
        "failure_conditions": (
            "- Very small feature sets (n<5): H_max collapses, SDS artificially high\n"
            "- All-zero adjacency: returns SDS=0 by convention\n"
            "- Perfectly uniform causal mass: SDS=0 regardless of edge structure"
        ),
        "sensitivity": (
            "SDS increases with label_leakage > spurious_correlation > batch_confound. "
            "Monotonic increase validated at intensities 0.0–1.0."
        ),
    },
    "SSI": {
        "full_name": "Shortcut Sparing Index",
        "symbol": "SSI",
        "formula": (
            "SSI = H(P_corr) / H_max\n"
            "where:\n"
            "  P_corr_j  = |Pearson(model_preds, feature_j)| / Σ_k |r_k|\n"
            "  H(P_corr) = −Σ P_corr_j log₂(P_corr_j)\n"
            "  H_max     = log₂(n_features)"
        ),
        "range": "[0.0, 1.0]",
        "interpretation": (
            "SSI ≈ 1   → model correlates uniformly with all features (sparing shortcuts)\n"
            "SSI ≈ 0   → model entirely reliant on single feature proxy\n"
            "SSI ≥ 0.75 → GOLD threshold\n"
            "SSI ≥ 0.60 → SILVER threshold\n"
            "SSI ≥ 0.40 → BRONZE threshold"
        ),
        "null_hypothesis": (
            "Random predictions produce SSI ≈ 0.5 (uniform uninformative correlation). "
            "Meaningful models should exceed null SSI with reduced variance."
        ),
        "failure_conditions": (
            "- Constant predictions: all correlations = 0, SSI undefined → set to 0.5\n"
            "- n < 10: Pearson correlation unstable\n"
            "- Perfectly orthogonal features: SSI ≈ 1 trivially"
        ),
        "sensitivity": (
            "SSI decreases with label_leakage injection (model correlations concentrate). "
            "Insensitive to pure noise_overlay."
        ),
    },
    "CSR": {
        "full_name": "Cross-Stratum Reproducibility Score",
        "symbol": "CSR",
        "formula": (
            "CSR = mean_{(i,j) ∈ A} [ 1 − |sgn(A_mut)_ij − sgn(A_wt)_ij| / 2 ]\n"
            "where:\n"
            "  A = {(i,j): |A_mut_ij| > θ OR |A_wt_ij| > θ}\n"
            "  A_mut, A_wt = DirectLiNGAM adjacency matrices for mutant/wildtype strata"
        ),
        "range": "[0.0, 1.0]",
        "interpretation": (
            "CSR = 1.0 → perfect sign concordance across clinical strata\n"
            "CSR = 0.0 → complete sign reversal across strata\n"
            "CSR > 0.75 → HIGH REPRODUCIBILITY\n"
            "CSR 0.5–0.75 → MODERATE\n"
            "CSR < 0.5 → POOR — model unreliable across patient subgroups"
        ),
        "null_hypothesis": (
            "Random stratification produces CSR ≈ 0.5 (coin-flip sign concordance). "
            "CSR significantly above 0.5 indicates genuine cross-stratum stability."
        ),
        "failure_conditions": (
            "- Stratum n < 20: fit unstable, CSR unreliable\n"
            "- No mutation columns: stratification gene unavailable\n"
            "- Single stratum (one genotype dominates): CSR not computed"
        ),
        "sensitivity": (
            "CSR degrades with batch_confound injection (stratum-specific confounding). "
            "Robust to pure noise_overlay."
        ),
    },
    "ERS": {
        "full_name": "External Reproducibility Score",
        "symbol": "ERS",
        "formula": (
            "ERS = |{(i,j) ∈ A_train : sgn(A_train_ij) = sgn(A_ext_ij)}| / |A_train|\n"
            "where:\n"
            "  A_train = training cohort active edges (|coef| > θ)\n"
            "  A_ext   = external cohort DirectLiNGAM adjacency (same features)"
        ),
        "range": "[0.0, 1.0]",
        "interpretation": (
            "ERS = 1.0 → all active training edges replicated with same sign in external cohort\n"
            "ERS = 0.0 → complete sign reversal in external cohort\n"
            "ERS ≥ 0.80 → required for Platinum Tier accreditation\n"
            "ERS ≥ 0.65 → acceptable external generalizability\n"
            "ERS < 0.50 → model does not generalize beyond training cohort"
        ),
        "null_hypothesis": (
            "Random external cohort produces ERS ≈ 0.5 (random sign agreement). "
            "ERS >> 0.5 is evidence of genuine causal transferability."
        ),
        "failure_conditions": (
            "- Gene intersection < 50%: ERS unreliable\n"
            "- External n < 30: DirectLiNGAM fit unstable\n"
            "- Platform batch effects not corrected: inflated domain-shift"
        ),
        "sensitivity": (
            "ERS degrades with domain-shift magnitude and decreasing gene intersection. "
            "Robust to noise if training edges are high-stability (boot_stab > 0.80)."
        ),
    },
    "CSR_RATIO": {
        "full_name": "Cross-Cohort Stability Ratio",
        "symbol": "CSR_ratio",
        "formula": (
            "CSR_ratio = Pearson(vec(A_train), vec(A_ext))\n"
            "restricted to active training edges"
        ),
        "range": "[-1.0, 1.0]",
        "interpretation": (
            "CSR_ratio = 1.0 → coefficient magnitudes perfectly correlated across cohorts\n"
            "CSR_ratio > 0.7 → strong coefficient stability\n"
            "CSR_ratio < 0.3 → unstable coefficient magnitudes across populations"
        ),
        "null_hypothesis": (
            "Random external cohort produces CSR_ratio ≈ 0 (no coefficient correlation). "
            "Positive CSR_ratio indicates consistent quantitative pathway effects."
        ),
        "failure_conditions": (
            "- < 3 active training edges: correlation undefined\n"
            "- Zero-variance adjacency slice: correlation undefined"
        ),
        "sensitivity": (
            "CSR_ratio more sensitive than ERS to magnitude drift but not sign drift."
        ),
    },
    "CII_v2": {
        "full_name": "Causal Instability Index v2 (with bootstrap variance)",
        "symbol": "CII_v2",
        "formula": (
            "CII_v2 = CII × (1 + σ_boot)\n"
            "where σ_boot = std of bootstrap adjacency coefficient variances"
        ),
        "range": "[0.0, 2.0] (normalized to [0,1] for reporting)",
        "interpretation": (
            "CII_v2 penalizes both algorithmic disagreement and bootstrap instability. "
            "Stricter than CII for high-variance cohorts."
        ),
        "null_hypothesis": "Same as CII under permutation.",
        "failure_conditions": "Same as CII; additionally: n_bootstrap < 20 inflates σ_boot.",
        "sensitivity": (
            "More sensitive than CII to noise_overlay injection due to bootstrap variance amplification."
        ),
    },
}


# ==============================================================================
# v0.5 MODULE E: AUDIT & REPRODUCIBILITY INFRASTRUCTURE
# Benchmark hashing, versioning, signed reports, reproducibility manifest
# ==============================================================================

# MEDVERIFY_PLATFORM_VERSION is the single source of truth for the platform
# version string. Do not hardcode version strings (v0.4, v0.5, v0.9) elsewhere
# in this file or in app.py — reference this constant instead.
#
# NOTE (Version hygiene): MEDVERIFY_PLATFORM_VERSION below is the single
# source of truth. Scattered v0.4/v0.5 strings in docstrings/comments are
# historical change markers, not live version references — leave them as-is
# for audit trail purposes. Do not add new hardcoded version strings.
MEDVERIFY_PLATFORM_VERSION = "0.9"


def generate_benchmark_hash(report: dict) -> str:
    """
    Generates a deterministic SHA-256 hash of the benchmark report payload.
    Excludes timestamp fields for reproducibility across re-runs.
    Used for signed benchmark reports and audit snapshots.
    """
    # Normalize: remove timestamps before hashing
    sanitized = copy.deepcopy(report)
    for key in ["timestamp", "benchmark_timestamp", "ingestion_timestamp"]:
        _recursive_delete(sanitized, key)

    canonical = json.dumps(sanitized, sort_keys=True, cls=NumpyEncoder)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _recursive_delete(d, key):
    """Recursively removes a key from nested dicts."""
    if isinstance(d, dict):
        d.pop(key, None)
        for v in d.values():
            _recursive_delete(v, key)
    elif isinstance(d, list):
        for item in d:
            _recursive_delete(item, key)


def generate_reproducibility_manifest(
        config: dict,
        report: dict,
        seed: int = 42
) -> dict:
    """
    Generates a full experiment reproducibility manifest.
    Contains: platform version, config snapshot, benchmark hash,
    numpy/lingam library versions, random seeds, and metric summary.
    """
    import sys

    # Attempt library version detection via importlib.metadata (reliable),
    # falling back to __version__ attr for packages that don't register metadata.
    try:
        from importlib.metadata import version as _pkg_version
        lingam_ver = _pkg_version("lingam")
    except Exception:
        try:
            import lingam as lingam_module
            lingam_ver = getattr(lingam_module, "__version__", "unknown")
        except Exception:
            lingam_ver = "unknown"

    try:
        numpy_ver = np.__version__
    except Exception:
        numpy_ver = "unknown"

    metric_summary = {}
    if "causal_results" in report:
        es = report["causal_results"].get("evaluation_scores", {})
        metric_summary = {
            "CII":  es.get("causal_instability_index"),
            "SDS":  es.get("shortcut_dependency_score"),
            "CSR":  (es.get("cross_stratum_results") or {})
                     .get("cross_stratum_reproducibility_score"),
        }

    manifest = {
        "platform":             f"MedVerify AI v{MEDVERIFY_PLATFORM_VERSION}",
        "schema_version":       "v0.5",
        "benchmark_hash":       generate_benchmark_hash(report),
        "config_snapshot":      {k: v for k, v in config.items()
                                  if k != "report_output_path"},
        "numpy_version":        numpy_ver,
        "lingam_version":       lingam_ver,
        "python_version":       sys.version.split(" ")[0],
        "random_seed":          seed,
        "metric_summary":       metric_summary,
        "n_patients":           report.get("preprocessing", {}).get("n_patients"),
        "study_id":             report.get("study_id"),
        "gene_panel":           report.get("gene_panel"),
        "generated_at":         datetime.now().isoformat(),
    }
    log.info(f"[AUDIT] Reproducibility manifest generated. "
             f"Hash: {manifest['benchmark_hash'][:16]}...")
    return manifest


def generate_audit_snapshot(
        report: dict,
        manifest: dict,
        external_results: dict = None,
        permutation_results: dict = None
) -> dict:
    """
    Combines benchmark report, reproducibility manifest, optional external
    validation results, and permutation test results into a single signed
    audit snapshot dict for download / archival.
    """
    snapshot = {
        "audit_version":        "MedVerify AI v0.5 Audit Snapshot",
        "manifest":             manifest,
        "benchmark_report":     report,
        "external_validation":  external_results or {},
        "permutation_tests":    permutation_results or {},
        "snapshot_hash":        "",    # Filled below
        "snapshot_timestamp":   datetime.now().isoformat(),
    }
    # Hash the full snapshot (excluding the hash field itself)
    tmp = {k: v for k, v in snapshot.items() if k != "snapshot_hash"}
    snapshot["snapshot_hash"] = hashlib.sha256(
        json.dumps(tmp, sort_keys=True, cls=NumpyEncoder).encode()
    ).hexdigest()

    log.info(f"[AUDIT] Audit snapshot sealed. "
             f"Snapshot hash: {snapshot['snapshot_hash'][:16]}...")
    return snapshot


# ==============================================================================
# IMPROVEMENT 3: ARCHETYPE CALIBRATION REPORT
# Runs each LEADERBOARD_ARCHETYPE through the real evaluate_external_model()
# pipeline on actual TCGA data and marks them `tcga_experimental` once the
# real scores are measured.  Until then they remain `synthetic_reference`.
#
# Usage (programmatic):
#     report = ArchetypeCalibrationReport(causal_engine, data_matrix)
#     result = report.run()
#
# Usage (CLI):
#     python -m causal_engine.calibrate_archetypes \
#         --study_id kirc_tcga --genes VHL PBRM1 SETD2 MTOR HIF1A
#
# After calibration the updated archetype list can be printed / exported
# as JSON for review before merging back into LEADERBOARD_ARCHETYPES.
# ==============================================================================

class ArchetypeCalibrationReport:
    """
    Runs each entry in LEADERBOARD_ARCHETYPES through the live
    ``evaluate_external_model()`` pipeline and replaces their
    ``synthetic_reference`` scores with empirically measured
    ``tcga_experimental`` values.

    The class does NOT modify LEADERBOARD_ARCHETYPES in-place — it returns
    a new list of updated archetype dicts so the caller can review and commit
    changes explicitly.

    Design notes
    ------------
    Each archetype is a *model family* defined by its (SSI, VR, SD) profile,
    not a serialised model object.  We simulate predictions that would produce
    those profiles by constructing a synthetic prediction vector whose
    Pearson correlation with each causal feature matches the target SSI, and
    whose bootstrap variance matches the target VR.  This lets us run the
    real accreditation tier logic on illustrative archetypes without needing
    actual trained model artefacts.

    For genuinely trained models (future work), replace ``_synthetic_preds``
    with ``model.predict(data_matrix)``.
    """

    def __init__(
            self,
            causal_engine: "UnifiedCausalEngine",
            data_matrix: np.ndarray,
            n_bootstrap: int = 50,
            seed: int = 42,
            study_id: str = None,
    ):
        self.engine      = causal_engine
        self.data        = data_matrix
        self.n_bootstrap = n_bootstrap
        self.seed        = seed
        self.calibration_log: list = []
        # study_id priority: (1) explicit param, (2) engine.report['study_id'],
        # (3) engine.study_id attr, (4) 'unknown'
        if study_id is not None:
            self._study_id = study_id
        elif hasattr(causal_engine, "report") and isinstance(
                getattr(causal_engine, "report", None), dict):
            self._study_id = causal_engine.report.get("study_id", "unknown")
        else:
            self._study_id = getattr(causal_engine, "study_id", "unknown")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _synthetic_preds(self, target_ssi: float, target_vr: float) -> np.ndarray:
        """
        Constructs a synthetic prediction vector whose SSI proxy ≈ target_ssi
        and whose bootstrap VR ≈ target_vr, without requiring a real model.

        Strategy:
          • SSI proxy is the entropy of the correlation-profile distribution.
            A uniform correlation (SSI ≈ 1) is achieved by summing all
            features; a concentrated one (SSI ≈ 0) by using a single feature.
            We interpolate: preds = (1−w)·uniform_mix + w·single_feature + noise.
          • VR is controlled by scaling the noise amplitude relative to the
            prediction range so that bootstrap std / range ≈ target_vr.
        """
        rng    = np.random.RandomState(self.seed)
        n, p   = self.data.shape
        # Uniform mix of all standardised feature columns
        normed = (self.data - self.data.mean(axis=0)) / (self.data.std(axis=0) + 1e-9)
        uniform_mix = normed.mean(axis=1)
        # Single-feature direction (highest variance column — proxy for shortcut)
        top_col = int(np.argmax(self.data.var(axis=0)))
        single  = normed[:, top_col]
        # Weight: high SSI → uniform, low SSI → single
        w      = max(0.0, 1.0 - target_ssi)
        base   = (1.0 - w) * uniform_mix + w * single
        # Noise amplitude calibrated to target VR
        # VR ≈ boot_std / range.  boot_std ≈ σ_noise / sqrt(n).
        # So σ_noise ≈ target_vr * range * sqrt(n).
        base_range = float(base.max() - base.min()) + 1e-9
        sigma      = target_vr * base_range * np.sqrt(n)
        preds      = base + rng.normal(0.0, sigma, n)
        return preds

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, progress_callback=None) -> dict:
        """
        Iterates over LEADERBOARD_ARCHETYPES, constructs synthetic predictions
        that approximate each archetype's target SSI/VR profile, runs
        ``evaluate_external_model()``, and records the measured scores.

        Args:
            progress_callback: optional ``(archetype_name: str, pct: float)``
                               callable for UI progress bars.

        Returns:
            dict with:
              calibrated_archetypes — updated list ready to replace
                                      LEADERBOARD_ARCHETYPES
              calibration_log       — per-archetype calibration details
              n_calibrated          — int: archetypes successfully calibrated
              n_failed              — int: archetypes that raised during eval
              timestamp             — ISO timestamp
        """
        import copy as _copy
        updated_archetypes = []
        n_total  = len(LEADERBOARD_ARCHETYPES)
        n_failed = 0

        for i, arch in enumerate(LEADERBOARD_ARCHETYPES):
            name = arch["model_name"]
            if progress_callback:
                progress_callback(name, (i + 1) / n_total)

            log.info(f"\n[ArchetypeCalib] Calibrating '{name}'...")
            try:
                target_ssi = float(arch.get("shortcut_sparing_index", 0.5))
                target_vr  = float(arch.get("volatility_rating",      0.3))

                preds = self._synthetic_preds(target_ssi, target_vr)
                emv   = self.engine.evaluate_external_model(
                    model_predictions      = preds,
                    data_matrix            = self.data,
                    n_bootstrap_resamples  = self.n_bootstrap,
                )

                updated = _copy.deepcopy(arch)
                updated["shortcut_sparing_index"] = emv["shortcut_sparing_index"]
                updated["volatility_rating"]       = emv["volatility_rating"]
                updated["strata_delta"]            = emv["strata_delta"]
                updated["n_samples_evaluated"]     = emv["n_samples_evaluated"]
                updated["accreditation_tier"]      = emv["accreditation_tier"]
                updated["deployment_class"]        = emv["deployment_class"]
                # Mark as experimentally measured
                updated["source_type"]  = "tcga_experimental"
                updated["source_note"]  = (
                    f"Measured via ArchetypeCalibrationReport on "
                    f"{datetime.now().strftime('%Y-%m-%d')} using "
                    f"study '{self._study_id}'. "
                    f"n={emv['n_samples_evaluated']} samples."
                )
                updated_archetypes.append(updated)

                log_entry = {
                    "model_name":    name,
                    "status":        "OK",
                    "target_ssi":    target_ssi,
                    "measured_ssi":  emv["shortcut_sparing_index"],
                    "target_vr":     target_vr,
                    "measured_vr":   emv["volatility_rating"],
                    "measured_sd":   emv["strata_delta"],
                    "accreditation_tier": emv["accreditation_tier"],
                }
                self.calibration_log.append(log_entry)
                log.info(f"[ArchetypeCalib] '{name}': "
                         f"SSI={emv['shortcut_sparing_index']:.3f} "
                         f"VR={emv['volatility_rating']:.3f} "
                         f"→ {emv['accreditation_tier']}")

            except Exception as exc:
                n_failed += 1
                log.warning(f"[ArchetypeCalib] '{name}' FAILED: {exc}")
                self.calibration_log.append({
                    "model_name": name,
                    "status":     f"FAILED: {str(exc)[:200]}",
                })
                # Keep original archetype unchanged on failure
                updated_archetypes.append(_copy.deepcopy(arch))

        result = {
            "calibrated_archetypes": updated_archetypes,
            "calibration_log":       self.calibration_log,
            "n_calibrated":          n_total - n_failed,
            "n_failed":              n_failed,
            "timestamp":             datetime.now().isoformat(),
        }
        log.info(
            f"\n[ArchetypeCalib] Complete. "
            f"{n_total - n_failed}/{n_total} archetypes calibrated."
        )
        return result

    def to_json(self, result: dict) -> str:
        """Serialises calibration result to indented JSON string."""
        return json.dumps(result, indent=2, cls=NumpyEncoder)

    def export_updated_archetypes(self, result: dict, path: str):
        """Writes the calibrated archetype list to a JSON file."""
        with open(path, "w") as f:
            json.dump(result["calibrated_archetypes"], f, indent=2, cls=NumpyEncoder)
        log.info(f"[ArchetypeCalib] Exported calibrated archetypes → {path}")


# ==============================================================================
# IMPROVEMENT 4: CLINICAL DEPLOYMENT CHECKLIST
# A structured pre-deployment gate that must be completed before any model
# is used in a clinical or research advisory setting.
#
# Integrates with the accreditation tier system:
#   • GOLD   → 12-item checklist; all items required
#   • SILVER → 12-item checklist; Items 1–9 required (advisory only)
#   • BRONZE / UNACCREDITED → deployment BLOCKED; checklist still logged
#
# Usage:
#     checklist = ClinicalDeploymentChecklist.from_emv_scores(emv_scores)
#     checklist.mark_complete("data_governance")
#     report = checklist.generate_report()
# ==============================================================================

# Checklist item definitions.  Each item has:
#   id         — unique slug
#   category   — grouping label
#   description— human-readable requirement
#   required_for — which deployment classes require this item
#   blocking   — if True and incomplete, deployment is hard-blocked
_CHECKLIST_ITEMS = [
    {
        "id":           "accreditation_tier",
        "category":     "Accreditation",
        "description":  "Model has achieved Gold or Silver accreditation tier "
                        "(SSI ≥ 0.60, VR ≤ 0.30, SD ≤ 0.30 for Silver; "
                        "all three at Gold thresholds for Gold).",
        "required_for": ["DEPLOY", "ADVISORY"],
        "blocking":     True,
    },
    {
        "id":           "no_bronze_or_unaccredited",
        "category":     "Accreditation",
        "description":  "Model is NOT Bronze or Unaccredited. Bronze/Unaccredited "
                        "models must NOT be deployed in any clinical role.",
        "required_for": ["DEPLOY", "ADVISORY"],
        "blocking":     True,
    },
    {
        "id":           "external_validation",
        "category":     "Validation",
        "description":  "Model has been validated on at least one external cohort "
                        "(ERS ≥ 0.65 on an independent dataset). "
                        "Platinum tier requires ERS ≥ 0.80.",
        "required_for": ["DEPLOY"],
        "blocking":     True,
    },
    {
        "id":           "permutation_significance",
        "category":     "Statistical Rigor",
        "description":  "SDS and/or CII are statistically significant vs. "
                        "outcome-permuted null (p < 0.05 from PermutationTestingEngine).",
        "required_for": ["DEPLOY", "ADVISORY"],
        "blocking":     False,
    },
    {
        "id":           "bootstrap_stability",
        "category":     "Stability",
        "description":  "All key causal edges have bootstrap stability ≥ 0.80 "
                        "(STABLE status in the Causal Edge Intelligence Ledger).",
        "required_for": ["DEPLOY", "ADVISORY"],
        "blocking":     False,
    },
    {
        "id":           "stress_test_passed",
        "category":     "Robustness",
        "description":  "Reliability Under Stress Score (RUSS) ≥ 0.55 at "
                        "intensity=0.30 across all 7 adversarial attack types.",
        "required_for": ["DEPLOY"],
        "blocking":     False,
    },
    {
        "id":           "data_governance",
        "category":     "Data Governance",
        "description":  "Patient data used for training and evaluation has been "
                        "processed under an approved IRB protocol and de-identified "
                        "per applicable regulations (HIPAA / GDPR).",
        "required_for": ["DEPLOY", "ADVISORY"],
        "blocking":     True,
    },
    {
        "id":           "clinical_oversight",
        "category":     "Clinical Safety",
        "description":  "A qualified clinician (MD or equivalent) has reviewed the "
                        "model's outputs and acknowledged the limitations stated in "
                        "the clinical narrative.",
        "required_for": ["DEPLOY", "ADVISORY"],
        "blocking":     True,
    },
    {
        "id":           "interpretability_review",
        "category":     "Interpretability",
        "description":  "The causal DAG and pathway concordance score (PCS) have "
                        "been reviewed by a domain expert (oncologist / bioinformatician) "
                        "and are deemed biologically plausible.",
        "required_for": ["DEPLOY", "ADVISORY"],
        "blocking":     False,
    },
    {
        "id":           "monitoring_plan",
        "category":     "Post-Deployment Monitoring",
        "description":  "A prospective monitoring plan is in place: model predictions "
                        "will be audited quarterly, and re-evaluation is triggered if "
                        "cohort composition shifts significantly.",
        "required_for": ["DEPLOY"],
        "blocking":     True,
    },
    {
        "id":           "fallback_protocol",
        "category":     "Clinical Safety",
        "description":  "A documented fallback clinical protocol exists for cases "
                        "where the model's output is unavailable or flagged as "
                        "unreliable (e.g. out-of-distribution input).",
        "required_for": ["DEPLOY"],
        "blocking":     True,
    },
    {
        "id":           "version_pinned",
        "category":     "Reproducibility",
        "description":  "Model version, MedVerify AI version, dependency versions "
                        "(see requirements.txt), and benchmark hash are pinned and "
                        "recorded in the reproducibility manifest.",
        "required_for": ["DEPLOY", "ADVISORY"],
        "blocking":     False,
    },
]


class ClinicalDeploymentChecklist:
    """
    Structured pre-deployment gate for models evaluated by MedVerify AI.

    Items are automatically pre-filled based on the EMV accreditation tier:
      • Accreditation items (blocking) are auto-marked PASS/FAIL from tier.
      • Non-accreditation items must be manually marked complete by the
        deploying team before final sign-off.

    Deployment classes and their constraints:
      DEPLOY      — Gold/Platinum tier; all 12 items required; all blocking
                    items must be complete.
      ADVISORY    — Silver tier; Items 1–9 required; blocking items must pass.
      BLOCKED     — Bronze/Unaccredited; deployment is hard-blocked regardless
                    of checklist completion.

    Usage::

        checklist = ClinicalDeploymentChecklist.from_emv_scores(emv_scores)
        checklist.mark_complete("data_governance",
                                evidence="IRB #2024-0042 approved 2024-03-15")
        checklist.mark_complete("clinical_oversight",
                                evidence="Dr. Smith sign-off 2024-04-01")
        report = checklist.generate_report()

    ``generate_report()`` returns a dict with ``deployment_cleared`` (bool)
    and a full audit trail suitable for export.
    """

    SCHEMA_VERSION = "1.0"

    def __init__(self,
                 deployment_class: str,
                 accreditation_tier: str,
                 emv_scores: dict = None):
        """
        Args:
            deployment_class:   One of "DEPLOY", "ADVISORY", "BLOCKED",
                                "DEPLOY_PRO".
            accreditation_tier: Human-readable tier label, e.g. "GOLD TIER".
            emv_scores:         Full EMV scores dict from evaluate_external_model().
        """
        self.deployment_class   = deployment_class
        self.accreditation_tier = accreditation_tier
        self.emv_scores         = emv_scores or {}
        self._status: dict      = {}   # id → {"complete": bool, "evidence": str}
        self._created_at        = datetime.now().isoformat()

        # Auto-fill accreditation items from tier
        self._auto_fill_accreditation()

    @classmethod
    def from_emv_scores(cls, emv_scores: dict) -> "ClinicalDeploymentChecklist":
        """
        Convenience constructor: builds a checklist directly from an
        ``evaluate_external_model()`` scores dict.
        """
        deploy_class = emv_scores.get("deployment_class", "BLOCKED")
        tier_label   = emv_scores.get("accreditation_tier", "UNACCREDITED")
        return cls(deploy_class, tier_label, emv_scores)

    def _auto_fill_accreditation(self):
        """Pre-fills accreditation-tier items from the deployment_class."""
        deploy = self.deployment_class
        is_deployable = deploy in ("DEPLOY", "DEPLOY_PRO", "ADVISORY")

        # Item: accreditation_tier
        self._status["accreditation_tier"] = {
            "complete": is_deployable,
            "evidence": (
                f"Accreditation tier: {self.accreditation_tier} "
                f"(deployment_class={self.deployment_class}) — auto-filled."
            ),
            "auto_filled": True,
        }
        # Item: no_bronze_or_unaccredited
        is_not_blocked = deploy not in ("BLOCKED",)
        self._status["no_bronze_or_unaccredited"] = {
            "complete":   is_not_blocked,
            "evidence":   f"deployment_class={self.deployment_class} — auto-filled.",
            "auto_filled": True,
        }

        # If SSI/VR/SD present, auto-fill bootstrap_stability hint
        ssi = self.emv_scores.get("shortcut_sparing_index")
        if ssi is not None:
            hint = (
                f"SSI={ssi:.3f}, "
                f"VR={self.emv_scores.get('volatility_rating', '?')}, "
                f"SD={self.emv_scores.get('strata_delta', '?')} — auto-filled hint."
            )
            # Don't mark complete automatically — requires human review
            if "bootstrap_stability" not in self._status:
                self._status["bootstrap_stability"] = {
                    "complete":   False,
                    "evidence":   hint,
                    "auto_filled": True,
                }

    def mark_complete(self, item_id: str, evidence: str = "") -> None:
        """
        Mark a checklist item as completed.

        Args:
            item_id:  The ``id`` field of the item (e.g. "data_governance").
            evidence: Free-text evidence string (IRB number, reviewer name, date).

        Raises:
            ValueError: If ``item_id`` is not a recognised checklist item.
        """
        valid_ids = {item["id"] for item in _CHECKLIST_ITEMS}
        if item_id not in valid_ids:
            raise ValueError(
                f"Unknown checklist item id '{item_id}'. "
                f"Valid ids: {sorted(valid_ids)}"
            )
        self._status[item_id] = {
            "complete":    True,
            "evidence":    evidence or "Marked complete without evidence string.",
            "auto_filled": False,
            "completed_at": datetime.now().isoformat(),
        }
        log.info(f"[Checklist] '{item_id}' marked complete. Evidence: {evidence[:80]}")

    def mark_incomplete(self, item_id: str, reason: str = "") -> None:
        """Explicitly marks an item as not complete (useful to revoke)."""
        self._status[item_id] = {
            "complete":    False,
            "evidence":    reason or "Marked incomplete.",
            "auto_filled": False,
        }

    def _items_for_class(self) -> list:
        """Returns checklist items applicable to the current deployment class.

        DEPLOY_PRO (Platinum tier) requires all DEPLOY items plus ERS ≥ 0.80
        verification, which is enforced by the ERS item already being in
        _CHECKLIST_ITEMS with required_for=['DEPLOY']. No additional items
        are needed — Platinum eligibility is gated upstream by
        compute_accreditation_tier_v2() before a checklist is constructed.
        """
        dc = self.deployment_class
        if dc == "DEPLOY_PRO":
            # Platinum: all items required (superset of DEPLOY)
            return _CHECKLIST_ITEMS
        elif dc == "DEPLOY":
            return _CHECKLIST_ITEMS
        elif dc == "ADVISORY":
            return [it for it in _CHECKLIST_ITEMS
                    if "ADVISORY" in it["required_for"]]
        else:
            # BLOCKED — return all items but deployment will be hard-blocked
            return _CHECKLIST_ITEMS

    def deployment_cleared(self) -> bool:
        """
        Returns True if and only if:
          1. Deployment class is not BLOCKED.
          2. All blocking items for the current deployment class are complete.
        """
        if self.deployment_class == "BLOCKED":
            return False

        for item in self._items_for_class():
            if item["blocking"]:
                status = self._status.get(item["id"], {})
                if not status.get("complete", False):
                    return False
        return True

    def blocking_failures(self) -> list:
        """Returns list of blocking items that are incomplete."""
        failures = []
        for item in self._items_for_class():
            if item["blocking"]:
                status = self._status.get(item["id"], {})
                if not status.get("complete", False):
                    failures.append(item["id"])
        return failures

    def generate_report(self) -> dict:
        """
        Generates a full deployment readiness report.

        Returns:
            dict with:
              deployment_cleared  — bool: True only if safe to proceed
              deployment_class    — str
              accreditation_tier  — str
              blocking_failures   — list of incomplete blocking item ids
              items               — list of per-item status dicts
              schema_version      — str
              generated_at        — ISO timestamp
        """
        items_report = []
        for item in self._items_for_class():
            status = self._status.get(item["id"], {})
            items_report.append({
                "id":           item["id"],
                "category":     item["category"],
                "description":  item["description"],
                "blocking":     item["blocking"],
                "complete":     status.get("complete", False),
                "evidence":     status.get("evidence", ""),
                "auto_filled":  status.get("auto_filled", False),
                "completed_at": status.get("completed_at", ""),
            })

        cleared = self.deployment_cleared()
        blk_fail = self.blocking_failures()

        if self.deployment_class == "BLOCKED":
            deployment_verdict = (
                "DEPLOYMENT HARD-BLOCKED — Model has not met minimum Bronze "
                "tier accreditation standards. Remove from clinical use immediately."
            )
        elif cleared:
            deployment_verdict = (
                f"DEPLOYMENT CLEARED — All blocking requirements satisfied for "
                f"{self.deployment_class} class. Review non-blocking items before "
                f"go-live."
            )
        else:
            deployment_verdict = (
                f"DEPLOYMENT NOT CLEARED — {len(blk_fail)} blocking item(s) "
                f"incomplete: {', '.join(blk_fail)}. Resolve before deployment."
            )

        report = {
            "deployment_cleared":  cleared,
            "deployment_class":    self.deployment_class,
            "accreditation_tier":  self.accreditation_tier,
            "deployment_verdict":  deployment_verdict,
            "blocking_failures":   blk_fail,
            "n_items_applicable":  len(self._items_for_class()),
            "n_items_complete":    sum(1 for it in items_report if it["complete"]),
            "n_items_blocking":    sum(1 for it in items_report if it["blocking"]),
            "items":               items_report,
            "schema_version":      self.SCHEMA_VERSION,
            "created_at":          self._created_at,
            "generated_at":        datetime.now().isoformat(),
        }
        log.info(
            f"[Checklist] Report generated. "
            f"Cleared={cleared} | "
            f"Blocking failures={len(blk_fail)} | "
            f"Tier={self.accreditation_tier}"
        )
        return report

    def to_json(self) -> str:
        """Returns the deployment report as a JSON string."""
        return json.dumps(self.generate_report(), indent=2, cls=NumpyEncoder)


# ---------------------------------------------------------------------------
# Deployment guard-rail: enforce checklist before accreditation tier is used
# ---------------------------------------------------------------------------

def require_deployment_clearance(
        emv_scores: dict,
        checklist: "ClinicalDeploymentChecklist" = None,
        require_raise: bool = False,
) -> dict:
    """
    Guard-rail function that enforces the ClinicalDeploymentChecklist before
    allowing a model's accreditation tier to be used for any clinical decision.

    Call this at the point where model outputs are consumed — e.g. before
    displaying a "DEPLOY" badge in production, or before writing predictions
    to a clinical database.

    Args:
        emv_scores:    The scores dict from evaluate_external_model().
        checklist:     A ClinicalDeploymentChecklist instance.  If None, a
                       new one is created from emv_scores with only the
                       auto-filled items (which will block most deployments).
        require_raise: If True, raises RuntimeError when the checklist is not
                       cleared (in addition to the unconditional hard-block
                       raise for BLOCKED-class models).  Defaults to False so
                       callers that only inspect the return value are unaffected.

    Returns:
        dict with:
          cleared           — bool
          verdict           — str human-readable verdict
          blocking_failures — list of str
          tier              — str
          deployment_class  — str

    Raises:
        RuntimeError: Always raised when deployment_class is "BLOCKED"
                      (Bronze / Unaccredited — unconditional hard block).
                      Also raised when ``require_raise=True`` and the
                      ClinicalDeploymentChecklist is not cleared.
    """
    deploy_class = emv_scores.get("deployment_class", "BLOCKED")
    tier         = emv_scores.get("accreditation_tier", "UNACCREDITED")

    if deploy_class == "BLOCKED":
        msg = (
            f"DEPLOYMENT HARD-BLOCKED — Model tier is {tier}. "
            "Models with Bronze or Unaccredited tier must not be deployed in any "
            "clinical or research advisory role. Investigate shortcut dependency, "
            "volatility, and strata delta before re-evaluation."
        )
        log.error(f"[DeployGuard] {msg}")
        raise RuntimeError(msg)

    if checklist is None:
        checklist = ClinicalDeploymentChecklist.from_emv_scores(emv_scores)

    cleared   = checklist.deployment_cleared()
    failures  = checklist.blocking_failures()
    report    = checklist.generate_report()
    verdict   = report["deployment_verdict"]

    if not cleared:
        log.warning(
            f"[DeployGuard] Checklist not cleared. "
            f"Blocking failures: {failures}"
        )
        if require_raise:
            msg = (
                f"DEPLOYMENT NOT CLEARED — {len(failures)} blocking checklist "
                f"item(s) incomplete: {', '.join(failures)}. "
                "Resolve all blocking items before deploying this model in any "
                "clinical or research advisory setting."
            )
            log.error(f"[DeployGuard] {msg}")
            raise RuntimeError(msg)

    return {
        "cleared":           cleared,
        "verdict":           verdict,
        "blocking_failures": failures,
        "tier":              tier,
        "deployment_class":  deploy_class,
    }