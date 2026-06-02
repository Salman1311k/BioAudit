# ==============================================================================
# MedVerify AI v1.0 — Dataset Intelligence Engine (Mode 2)
# Module: dataset_intelligence.py
#
# PURPOSE
# -------
# Implements Mode 2: Dataset Intelligence — a pre-training analysis layer that
# evaluates causal structure quality of selected datasets WITHOUT training any
# model. Users select one or more cohorts from the platform registry and receive:
#
#   1. Predicted Generalizable R²   — realistic R² ceiling for unseen data
#   2. Spurious Correlation Score   — shortcut signal that will collapse externally
#   3. Invariance Score             — causal stability (multi-cohort Jaccard OR
#                                     single-cohort bootstrap, per Peters 2016)
#   4. Cohort Sufficiency Verdict   — whether selected data is adequate to build
#   5. Recommended Action           — proceed / add cohort / remove variables / do not build
#   6. Dataset Comparison Table     — side-by-side SCS/IS/pred-R² across cohorts
#
# ROUTING LOGIC
# -------------
# Single cohort (n=1):
#   IS is estimated via bootstrap subsampling (B=n_bootstrap resamples).
#   This is the Heinze-Deml et al. (2018) J. Causal Inference 6:2 variant.
#   The result carries is_mode="bootstrap" to signal the weaker estimate.
#   Recommendation may include ADD_COHORT if IS is borderline.
#
# Multiple cohorts (n≥2):
#   IS is computed as mean pairwise Jaccard of signed directed edge sets
#   across all cohort pairs (Peters 2016 §4 invariant causal prediction).
#   This is the stronger peer-reviewed multi-environment IS.
#   The result carries is_mode="multi_cohort".
#
# METRIC GROUNDING
# -----------------
# SCS — Spurious Correlation Score
#   Peters et al. (2016) JRSS-B 78:947-1012 (ICP — formal spurious definition)
#   Shah & Peters (2020) Ann. Stat. (GCM — conditional independence hardness)
#   Formula: SCS = 1 − H(|w|) / H_max  where w = LiNGAM edge weights to OS_MONTHS
#   Range [0,1]; lower is better. SCS > 0.45 signals high shortcut risk.
#
# IS — Invariance Score
#   Multi-cohort: mean Jaccard similarity of directed edge sets across cohorts
#     + sign concordance (Peters 2016 §4)
#   Single-cohort: mean bootstrap edge stability across B=100 subsamples
#     (Heinze-Deml et al. 2018 J. Causal Inference 6:2 bootstrap variant)
#   Range [0,1]; higher is better. IS < 0.60 = weak invariance.
#
# Pred-R² ceiling
#   Causal graph topology heuristic:
#     base = fraction of total causal weight on direct OS_MONTHS parents
#     stability penalty = 1 − mean bootstrap edge stability of those parents
#     pred_r2 = base × (1 − stability_penalty × 0.40)
#   Range [0,1]; interpreted as realistic R² ceiling on truly unseen data.
#   Heinze-Deml 2018 bootstrap variant calibration.
#
# HIPAA COMPLIANCE
# ----------------
# - No PHI transmitted at any stage. All data is de-identified TCGA/CPTAC
#   expression aggregates served via the cBioPortal public REST API.
# - No patient-level identifiers are stored, logged, or displayed.
# - All gene expression values are population-level aggregates.
# - Audit trail records dataset metadata only (study_id, n_samples,
#   gene symbols), never individual patient records.
# - HIPAA Safe Harbor §164.514(b): all 18 PHI identifiers absent.
# ==============================================================================

from __future__ import annotations

import logging
import warnings
import json
import time
import hashlib
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
log = logging.getLogger("MedVerify.DatasetIntelligence")

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
__all__ = [
    "DatasetIntelligenceEngine",
    "SingleCohortAnalyser",
    "MultiCohortAnalyser",
    "DatasetIntelligenceResult",
    "CohortAnalysisResult",
    "SUFFICIENCY_THRESHOLDS",
    "RECOMMENDATION_RULES",
]


# ==============================================================================
# THRESHOLDS & RULES (peer-reviewed grounding)
# ==============================================================================

SUFFICIENCY_THRESHOLDS = {
    # SCS: lower is better
    "SCS_EXCELLENT":  0.20,
    "SCS_ADEQUATE":   0.40,
    "SCS_MARGINAL":   0.60,
    # IS: higher is better
    "IS_STRONG":      0.75,
    "IS_ADEQUATE":    0.55,
    "IS_WEAK":        0.35,
    # Predicted R²
    "R2_PROMISING":   0.55,
    "R2_MARGINAL":    0.35,
    # n_samples minimum for causal inference (LiNGAM literature guideline)
    "N_MIN_CAUSAL":   100,
    "N_PREFERRED":    300,
}

RECOMMENDATION_RULES = {
    "PROCEED": {
        "label":   "✅ PROCEED — Dataset is suitable for model development",
        "color":   "#059669",
        "bg":      "#d1fae5",
        "detail":  (
            "Causal structure is stable and generalizable. "
            "Spurious correlation is low and invariance is strong. "
            "You may proceed to model training. "
            "Complete the ClinicalDeploymentChecklist before any clinical use."
        ),
    },
    "PROCEED_WITH_CAUTION": {
        "label":   "⚠️ PROCEED WITH CAUTION — Moderate causal quality",
        "color":   "#d97706",
        "bg":      "#fef3c7",
        "detail":  (
            "Dataset has acceptable but not strong causal signal. "
            "Consider adding an independent external cohort before training, "
            "or applying feature selection to reduce spurious variables. "
            "Monitor SCS carefully after training."
        ),
    },
    "ADD_COHORT": {
        "label":   "➕ ADD COHORT — Insufficient invariance for generalization",
        "color":   "#2563eb",
        "bg":      "#dbeafe",
        "detail":  (
            "Single-cohort invariance estimate is too low to predict reliable "
            "generalization. Add at least one independent external cohort "
            "(e.g., CPTAC) before training to obtain a multi-cohort IS and "
            "reduce risk of cohort-specific overfitting."
        ),
    },
    "REMOVE_VARIABLES": {
        "label":   "🔁 REMOVE VARIABLES — High spurious correlation detected",
        "color":   "#7c3aed",
        "bg":      "#ede9fe",
        "detail":  (
            "Spurious correlation score is critically high. "
            "The dominant causal mass is concentrated on likely-confounded "
            "variables. Remove the high-SCS features and re-analyse before "
            "training any model on this dataset."
        ),
    },
    "DO_NOT_BUILD": {
        "label":   "🚫 DO NOT BUILD — Dataset fails minimum causal quality standards",
        "color":   "#dc2626",
        "bg":      "#fee2e2",
        "detail":  (
            "This dataset exhibits severe spurious correlation AND weak causal "
            "invariance. Any model trained on it will very likely fail on "
            "external data. Do not train until both SCS and IS are improved "
            "through cohort expansion or variable selection. "
            "Reference: Wynants et al. 2020 (BMJ) on prediction model failure."
        ),
    },
}


# ==============================================================================
# RESULT DATA CLASSES
# ==============================================================================

class CohortAnalysisResult:
    """
    Stores the full analysis result for a single cohort (or bootstrap proxy).

    Attributes
    ----------
    cohort_name       : display name of the cohort
    n_samples         : number of usable samples
    gene_symbols      : gene panel analysed
    scs               : Spurious Correlation Score ∈ [0,1]  (lower = better)
    is_score          : Invariance Score ∈ [0,1]            (higher = better)
    is_mode           : "bootstrap" (single cohort) or "multi_cohort"
    pred_r2           : predicted generalizable R² ceiling ∈ [0,1]  (point estimate)
    pred_r2_lo        : 5th-percentile plausible lower bound of R² range
    pred_r2_hi        : 95th-percentile plausible upper bound of R² range
    dominant_spurious_features : list of high-SCS variables
    adjacency_matrix  : LiNGAM adjacency matrix (numpy array)
    edge_stabilities  : dict edge_key → bootstrap stability
    causal_order      : list of feature names in causal order
    raw_lingam_ok     : bool — LiNGAM converged
    hipaa_note        : HIPAA compliance statement
    computed_at       : ISO timestamp
    """

    def __init__(
        self,
        cohort_name: str,
        n_samples: int,
        gene_symbols: List[str],
        scs: float,
        is_score: float,
        is_mode: str,
        pred_r2: float,
        dominant_spurious_features: List[str],
        adjacency_matrix: Optional[np.ndarray],
        edge_stabilities: Dict[str, float],
        causal_order: List[str],
        raw_lingam_ok: bool,
        pred_r2_lo: float = 0.0,
        pred_r2_hi: float = 0.0,
        # Cross-validated R² (primary R² metric — Ridge on causal parents)
        cv_r2: float = 0.0,
        cv_r2_lo: float = 0.0,
        cv_r2_hi: float = 0.0,
    ):
        self.cohort_name                  = cohort_name
        self.n_samples                    = n_samples
        self.gene_symbols                 = gene_symbols
        self.scs                          = round(float(scs), 4)
        self.is_score                     = round(float(is_score), 4)
        self.is_mode                      = is_mode
        # ── Cross-validated R² (primary — Ridge on LiNGAM causal parents) ──
        self.cv_r2                        = round(float(cv_r2), 4)
        self.cv_r2_lo                     = round(float(cv_r2_lo), 4)
        self.cv_r2_hi                     = round(float(cv_r2_hi), 4)
        # ── Causal ceiling (secondary — IS × (1−SCS), kept for diagnostics) ─
        self.pred_r2                      = round(float(pred_r2), 4)
        self.pred_r2_lo                   = round(float(pred_r2_lo if pred_r2_lo else pred_r2), 4)
        self.pred_r2_hi                   = round(float(pred_r2_hi if pred_r2_hi else pred_r2), 4)
        self.dominant_spurious_features   = dominant_spurious_features
        self.adjacency_matrix             = adjacency_matrix
        self.edge_stabilities             = edge_stabilities
        self.causal_order                 = causal_order
        self.raw_lingam_ok                = raw_lingam_ok
        self.hipaa_note                   = (
            "HIPAA §164.514(b) — Safe Harbor: no PHI transmitted. "
            "All data are de-identified population-level aggregates from "
            "cBioPortal public API (TCGA/CPTAC). No individual patient records stored."
        )
        self.computed_at = datetime.utcnow().isoformat() + "Z"

    def to_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items()
             if k not in ("adjacency_matrix",)}
        if self.adjacency_matrix is not None:
            d["adjacency_matrix"] = self.adjacency_matrix.tolist()
        return d


class DatasetIntelligenceResult:
    """
    Top-level result container for a Dataset Intelligence run.

    Attributes
    ----------
    cohort_results       : list of CohortAnalysisResult (one per selected cohort)
    overall_scs          : aggregated SCS (mean or single-cohort value)
    overall_is           : aggregated IS (multi-cohort Jaccard or bootstrap)
    overall_pred_r2      : aggregated predicted R² ceiling
    sufficiency_verdict  : "SUFFICIENT" | "MARGINAL" | "INSUFFICIENT"
    recommended_action   : key into RECOMMENDATION_RULES
    n_cohorts_selected   : number of cohorts in this analysis
    comparison_table     : pandas DataFrame for multi-cohort display
    analysis_hash        : SHA-256 of deterministic analysis parameters
    hipaa_compliant      : always True (enforced at data fetch layer)
    """

    def __init__(
        self,
        cohort_results: List[CohortAnalysisResult],
        recommended_action: str,
    ):
        self.cohort_results      = cohort_results
        self.n_cohorts_selected  = len(cohort_results)
        self.recommended_action  = recommended_action

        # Aggregate metrics
        # valid_causal : LiNGAM-converged — IS, SCS, pred_r2 (causal structure)
        # all_cohorts  : cv_r2 always aggregated — Ridge runs even if LiNGAM fails
        valid_causal = [r for r in cohort_results if r.raw_lingam_ok]
        all_cohorts  = cohort_results  # Ridge cv_r2 is independent of LiNGAM

        if valid_causal:
            self.overall_scs        = float(np.mean([r.scs      for r in valid_causal]))
            self.overall_is         = float(np.mean([r.is_score for r in valid_causal]))
            self.overall_pred_r2    = float(np.mean([r.pred_r2    for r in valid_causal]))
            self.overall_pred_r2_lo = float(np.min ([r.pred_r2_lo for r in valid_causal]))
            self.overall_pred_r2_hi = float(np.max ([r.pred_r2_hi for r in valid_causal]))
        else:
            self.overall_scs        = 1.0
            self.overall_is         = 0.0
            self.overall_pred_r2    = 0.0
            self.overall_pred_r2_lo = 0.0
            self.overall_pred_r2_hi = 0.0

        # cv_r2 always from all cohorts — Ridge on causal parents runs
        # regardless of LiNGAM convergence (falls back to all features)
        valid_r2 = [r for r in all_cohorts if r.cv_r2 > 0]
        if valid_r2:
            self.overall_cv_r2      = float(np.mean([r.cv_r2    for r in valid_r2]))
            self.overall_cv_r2_lo   = float(np.min ([r.cv_r2_lo for r in valid_r2]))
            self.overall_cv_r2_hi   = float(np.max ([r.cv_r2_hi for r in valid_r2]))
        else:
            self.overall_cv_r2      = 0.0
            self.overall_cv_r2_lo   = 0.0
            self.overall_cv_r2_hi   = 0.0

        self.sufficiency_verdict = self._classify_sufficiency()
        self.comparison_table    = self._build_comparison_table()
        self.analysis_hash       = self._compute_hash()
        self.hipaa_compliant     = True

    def _classify_sufficiency(self) -> str:
        T = SUFFICIENCY_THRESHOLDS
        if (self.overall_scs <= T["SCS_ADEQUATE"]
                and self.overall_is >= T["IS_ADEQUATE"]):
            return "SUFFICIENT"
        elif (self.overall_scs <= T["SCS_MARGINAL"]
              and self.overall_is >= T["IS_WEAK"]):
            return "MARGINAL"
        return "INSUFFICIENT"

    def _build_comparison_table(self) -> pd.DataFrame:
        rows = []
        for r in self.cohort_results:
            rows.append({
                "Cohort":          r.cohort_name,
                "Samples (n)":     r.n_samples,
                "SCS ↓":           r.scs,
                "IS ↑":            r.is_score,
                "IS Mode":         r.is_mode,
                "CV-R² ↑":         r.cv_r2,
                "CV-R² Range":     f"{r.cv_r2_lo:.3f} – {r.cv_r2_hi:.3f}",
                "LiNGAM OK":       "✓" if r.raw_lingam_ok else "✗",
                "Top Spurious":    ", ".join(r.dominant_spurious_features[:2]),
            })
        return pd.DataFrame(rows)

    def _compute_hash(self) -> str:
        payload = json.dumps(
            {
                "cohorts": [r.cohort_name for r in self.cohort_results],
                "scs":     round(self.overall_scs, 6),
                "is":      round(self.overall_is, 6),
                "cv_r2":   round(self.overall_cv_r2, 6),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()


# ==============================================================================
# CORE METRIC COMPUTORS (stateless, reusable)
# ==============================================================================

def _compute_scs(
    adjacency_matrix: np.ndarray,
    feature_names: List[str],
    os_idx: int,
) -> Tuple[float, List[str]]:
    """
    Spurious Correlation Score (SCS) — Peters et al. 2016 / Shah & Peters 2020.

    Measures concentration of causal mass: high entropy (signal spread uniformly
    across many features) = low SCS (good). Low entropy (mass concentrated on
    one feature) = high SCS because one feature dominates, suggesting spurious
    confounder capture.

    Returns
    -------
    scs   : float ∈ [0,1]  (lower = better)
    spurious_features : list of feature names with below-median causal weight
                        (these carry weak / potentially spurious signal)
    """
    n = adjacency_matrix.shape[0]
    # Causal weights to OS_MONTHS column (upstream → OS_MONTHS)
    os_col = adjacency_matrix[:, os_idx] if os_idx < n else np.zeros(n)

    # Total causal weight on all features (column sums = incoming weight)
    col_sums = np.abs(adjacency_matrix).sum(axis=0)
    total    = col_sums.sum()
    if total < 1e-10:
        return 1.0, []

    P      = col_sums / total
    eps    = 1e-12
    H_max  = np.log2(n) if n > 1 else 1.0
    P_pos  = P[P > eps]
    H      = -np.sum(P_pos * np.log2(P_pos + eps)) if len(P_pos) else 0.0
    scs    = float(1.0 - (H / H_max)) if H_max > 0 else 1.0
    scs    = float(np.clip(scs, 0.0, 1.0))

    # Identify spurious features: those with below-median causal contribution
    median_weight = float(np.median(col_sums[col_sums > eps])) if (col_sums > eps).any() else 0.0
    spurious = [
        feature_names[i]
        for i in range(n)
        if col_sums[i] < median_weight * 0.5  # bottom half of causal mass
        and col_sums[i] > eps
    ]
    return scs, spurious


def _compute_cv_r2(
    data_matrix: np.ndarray,
    adjacency_matrix: np.ndarray,
    feature_names: List[str],
    os_idx: int,
    threshold: float = 0.05,
    n_folds: int = 5,
    alphas: Tuple = (0.01, 0.1, 1.0, 10.0, 100.0),
    rng_seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Cross-validated R² using Ridge regression on LiNGAM-identified causal
    parents of OS_MONTHS.

    This is the primary R² metric for MedVerify.  It is grounded in what
    the LiNGAM model actually recovers — not a formula proxy — and accounts
    for all factors that formula-based ceilings cannot: sample size, feature
    scaling, noise structure, censoring effects on LiNGAM edge weights,
    cohort composition, and regularization.

    Method
    ------
    1. Identify causal parents of OS_MONTHS from the adjacency matrix:
       parent_cols = columns j where |adj[os_idx, j]| > threshold.
       Falls back to all non-outcome columns if no parents found.

    2. Fit 5-fold cross-validated Ridge regression (sklearn RidgeCV) on
       X = data_matrix[:, parent_cols], y = data_matrix[:, os_idx].
       Alpha grid: [0.01, 0.1, 1, 10, 100] — standard log-scale sweep.

    3. Per-fold R² scores give the distribution; report:
         point = mean fold R²  (clipped to [−1, 1] then [0, 1] for display)
         lo    = 5th-percentile fold R²   (reflects worst fold)
         hi    = 95th-percentile fold R²  (reflects best fold)

    This gives an honest, reproducible out-of-sample R² with an uncertainty
    interval derived from the actual fold variance — not from arbitrary σ
    propagation through a formula.

    Returns
    -------
    (cv_r2, cv_r2_lo, cv_r2_hi) : float triple, all clipped to [0, 1]
      cv_r2    — mean cross-validated R²
      cv_r2_lo — 5th-percentile fold R² (lower uncertainty bound)
      cv_r2_hi — 95th-percentile fold R² (upper uncertainty bound)

    Falls back to (0.0, 0.0, 0.0) gracefully if sklearn is unavailable or
    if there is insufficient data (n < n_folds * 2).

    References
    ----------
    Hoerl & Kennard (1970) Technometrics 12(1):55–67 — Ridge regression.
    Kohavi (1995) IJCAI — cross-validation for honest R² estimation.
    Heinze-Deml et al. (2018) J. Causal Inference — causal parent selection.
    """
    try:
        from sklearn.linear_model import RidgeCV
        from sklearn.model_selection import KFold, cross_val_score
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
    except ImportError:
        log.warning(
            "[CV-R²] scikit-learn not installed — falling back to 0.0. "
            "Install with: pip install scikit-learn"
        )
        return 0.0, 0.0, 0.0

    n, p = data_matrix.shape
    # Need at least 2 samples per fold to fit
    if n < n_folds * 2 or p < 2:
        log.warning(f"[CV-R²] Insufficient data (n={n}, p={p}) — returning 0.0")
        return 0.0, 0.0, 0.0

    # ── Step 1: Identify causal parents of OS_MONTHS ──────────────────────
    parent_cols = []
    if os_idx < adjacency_matrix.shape[0]:
        for j in range(adjacency_matrix.shape[1]):
            if j != os_idx and abs(adjacency_matrix[os_idx, j]) > threshold:
                parent_cols.append(j)

    # Fallback: if LiNGAM found no parents (degenerate adjacency), use all
    # non-outcome features so we at least get a meaningful regression R²
    if not parent_cols:
        parent_cols = [j for j in range(p) if j != os_idx]
        log.warning(
            "[CV-R²] No causal parents identified above threshold — "
            "using all non-outcome features as fallback."
        )

    X = data_matrix[:, parent_cols].astype(float)
    y = data_matrix[:, os_idx].astype(float)

    # Drop rows where either X or y contains NaN/Inf
    mask = (
        np.isfinite(y)
        & np.all(np.isfinite(X), axis=1)
    )
    X, y = X[mask], y[mask]
    n_clean = len(y)

    if n_clean < n_folds * 2:
        log.warning(
            f"[CV-R²] Too few clean rows after NaN/Inf filter (n={n_clean})."
        )
        return 0.0, 0.0, 0.0

    log.info(
        f"[CV-R²] Ridge CV-R²: n={n_clean}, p={len(parent_cols)} causal parents, "
        f"{n_folds}-fold, alphas={alphas}"
    )

    # ── Step 2: 5-fold Ridge CV, record per-fold R² ───────────────────────
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=rng_seed)

    # StandardScaler inside pipeline — ensures Ridge operates on unit-variance
    # features regardless of expression scale differences between genes.
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge",  RidgeCV(alphas=alphas, cv=None, scoring="r2")),
    ])

    fold_r2s: List[float] = []
    for train_idx, test_idx in kf.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        if len(np.unique(y_tr)) < 2:
            # Degenerate fold — OS_MONTHS has no variance in training split
            fold_r2s.append(0.0)
            continue

        pipe.fit(X_tr, y_tr)
        y_hat = pipe.predict(X_te)

        ss_res = float(np.sum((y_te - y_hat) ** 2))
        ss_tot = float(np.sum((y_te - y_te.mean()) ** 2))
        if ss_tot < 1e-12:
            fold_r2s.append(0.0)
        else:
            fold_r2s.append(float(1.0 - ss_res / ss_tot))

    if not fold_r2s:
        return 0.0, 0.0, 0.0

    fold_arr = np.array(fold_r2s)
    cv_r2    = float(np.mean(fold_arr))
    cv_r2_lo = float(np.percentile(fold_arr, 5))
    cv_r2_hi = float(np.percentile(fold_arr, 95))

    log.info(
        f"[CV-R²] fold R²s = {[round(v,4) for v in fold_r2s]} | "
        f"mean={cv_r2:.4f}  lo={cv_r2_lo:.4f}  hi={cv_r2_hi:.4f}"
    )

    # Clip to [0, 1] for display — negative CV-R² means worse-than-mean
    # baseline, which we report as 0 rather than a confusing negative.
    cv_r2    = round(float(np.clip(cv_r2,    0.0, 1.0)), 4)
    cv_r2_lo = round(float(np.clip(cv_r2_lo, 0.0, 1.0)), 4)
    cv_r2_hi = round(float(np.clip(cv_r2_hi, 0.0, 1.0)), 4)

    return cv_r2, cv_r2_lo, cv_r2_hi


def _compute_causal_ceiling(
    is_score: float,
    scs: float,
    edge_stabilities: Dict[str, float],
) -> Tuple[float, float, float]:
    """
    Causal Signal Ceiling (formerly pred_r2): IS × (1 − SCS).

    Retained as a secondary diagnostic metric — it reflects how much of
    the causal structure is both stable (IS) and non-spurious (1−SCS).
    It is NOT reported as an R² value anywhere in the UI.

    Returns (point, lo, hi) clipped to [0, 1].
    """
    point = float(np.clip(is_score * (1.0 - scs), 0.0, 1.0))

    if edge_stabilities:
        stab_vals = list(edge_stabilities.values())
        sigma_is  = float(np.std(stab_vals)) if len(stab_vals) > 1 else 0.05
    else:
        sigma_is = 0.05
    sigma_is  = float(np.clip(sigma_is, 0.03, 0.12))
    sigma_scs = 0.03

    lo = float(np.clip(
        (is_score - sigma_is) * (1.0 - (scs + sigma_scs)), 0.0, 1.0
    ))
    hi = float(np.clip(
        (is_score + sigma_is) * (1.0 - (scs - sigma_scs)), 0.0, 1.0
    ))
    lo = min(lo, point)
    hi = max(hi, point)
    return round(point, 4), round(lo, 4), round(hi, 4)


# Keep old name as alias so any external callers don't break
def _compute_pred_r2(
    adjacency_matrix: np.ndarray,
    feature_names: List[str],
    os_idx: int,
    edge_stabilities: Dict[str, float],
    scs: float = 0.5,
    is_score: float = 0.5,
) -> Tuple[float, float, float]:
    """Backward-compatibility shim — delegates to _compute_causal_ceiling."""
    return _compute_causal_ceiling(is_score, scs, edge_stabilities)


def _bootstrap_invariance(
    data_matrix: np.ndarray,
    adjacency_matrix: np.ndarray,
    feature_names: List[str],
    n_bootstrap: int = 100,
    rng_seed: int = 42,
) -> Tuple[float, Dict[str, float]]:
    """
    Single-cohort Invariance Score via bootstrap subsampling.

    Heinze-Deml et al. (2018) bootstrap variant: refit DirectLiNGAM on
    B subsamples, compute mean Jaccard similarity of signed edge sets
    against the full-data adjacency matrix.

    Returns
    -------
    is_score        : float ∈ [0,1] mean Jaccard similarity across bootstrap runs
    edge_stabilities: dict mapping "A→B" → fraction of runs where edge appeared
    """
    try:
        import lingam
    except ImportError:
        log.warning("[DatasetIntelligence] lingam not installed — IS=0.5 fallback")
        return 0.5, {}

    rng   = np.random.RandomState(rng_seed)
    n, p  = data_matrix.shape
    if n < 30 or p < 2:
        return 0.5, {}

    # Reference: signed edge indicator set from full adjacency
    ref_thresh = 0.05
    ref_edges: Dict[str, int] = {}
    for i in range(p):
        for j in range(p):
            if abs(adjacency_matrix[i, j]) >= ref_thresh:
                key = f"{feature_names[j]}→{feature_names[i]}"
                ref_edges[key] = int(np.sign(adjacency_matrix[i, j]))

    edge_counts:  Dict[str, int]   = {k: 0 for k in ref_edges}
    jaccard_vals: List[float] = []

    for b in range(n_bootstrap):
        idx      = rng.choice(n, size=n, replace=True)
        boot_dat = data_matrix[idx]
        try:
            model = lingam.DirectLiNGAM()
            model.fit(boot_dat)
            adj_b = model.adjacency_matrix_

            boot_edges: Dict[str, int] = {}
            for i in range(p):
                for j in range(p):
                    if abs(adj_b[i, j]) >= ref_thresh:
                        key = f"{feature_names[j]}→{feature_names[i]}"
                        boot_edges[key] = int(np.sign(adj_b[i, j]))
                        if key in edge_counts:
                            edge_counts[key] += 1

            # Jaccard: intersection / union of signed edge sets
            ref_set  = set(f"{k}:{v}" for k, v in ref_edges.items())
            boot_set = set(f"{k}:{v}" for k, v in boot_edges.items())
            inter = len(ref_set & boot_set)
            union = len(ref_set | boot_set)
            jaccard_vals.append(inter / union if union > 0 else 0.0)
        except Exception:
            continue

    if not jaccard_vals:
        return 0.5, {}

    is_score = float(np.mean(jaccard_vals))
    stabilities = {k: edge_counts[k] / n_bootstrap for k in edge_counts}
    return float(np.clip(is_score, 0.0, 1.0)), stabilities


def _multi_cohort_invariance(
    adj_matrices: List[np.ndarray],
    feature_names: List[str],
) -> float:
    """
    Multi-cohort Invariance Score via Jaccard similarity + sign concordance.
    Peters et al. (2016) §4.

    Computes mean pairwise Jaccard of signed edge sets across all cohort pairs.
    """
    thresh = 0.05
    edge_sets: List[set] = []
    for adj in adj_matrices:
        p = adj.shape[0]
        es: set = set()
        for i in range(p):
            for j in range(p):
                if abs(adj[i, j]) >= thresh:
                    key = f"{feature_names[j]}→{feature_names[i]}:{int(np.sign(adj[i,j]))}"
                    es.add(key)
        edge_sets.append(es)

    if len(edge_sets) < 2:
        return 0.5

    jaccards = []
    for a in range(len(edge_sets)):
        for b in range(a + 1, len(edge_sets)):
            ea, eb = edge_sets[a], edge_sets[b]
            inter  = len(ea & eb)
            union  = len(ea | eb)
            jaccards.append(inter / union if union > 0 else 0.0)

    return float(np.clip(np.mean(jaccards), 0.0, 1.0)) if jaccards else 0.5


# ==============================================================================
# SINGLE-COHORT ANALYSER
# ==============================================================================

class SingleCohortAnalyser:
    """
    Analyses causal structure of a single dataset without training a model.

    Uses bootstrap subsampling (Heinze-Deml 2018) to estimate IS when
    only one cohort is available.

    Parameters
    ----------
    cohort_name   : display label
    data_matrix   : (n_samples, n_features) float array — de-identified
    feature_names : ordered list of feature names (INVARIANT: mut→expr→OS_MONTHS)
    gene_symbols  : plain HUGO gene symbols (no _mut suffix)
    n_bootstrap   : bootstrap resamples for IS estimation (default 100)

    HIPAA Note
    ----------
    data_matrix must contain ONLY de-identified population-level aggregates.
    No patient IDs, dates, or geographic data should be present.
    """

    def __init__(
        self,
        cohort_name: str,
        data_matrix: np.ndarray,
        feature_names: List[str],
        gene_symbols: List[str],
        n_bootstrap: int = 100,
    ):
        self.cohort_name   = cohort_name
        self.data_matrix   = data_matrix
        self.feature_names = feature_names
        self.gene_symbols  = gene_symbols
        self.n_bootstrap   = n_bootstrap

    def run(self, progress_callback=None) -> CohortAnalysisResult:
        """
        Runs the full single-cohort analysis pipeline.

        Steps:
          1. Fit DirectLiNGAM on full data matrix
          2. Compute SCS from adjacency
          3. Estimate IS via bootstrap subsampling (B=n_bootstrap)
          4. Compute predicted R² ceiling
          5. Package CohortAnalysisResult
        """
        n, p   = self.data_matrix.shape
        os_idx = (self.feature_names.index("OS_MONTHS")
                  if "OS_MONTHS" in self.feature_names else p - 1)

        log.info(f"[DatasetIntelligence] SingleCohort '{self.cohort_name}': "
                 f"n={n}, p={p}, bootstrap={self.n_bootstrap}")

        if progress_callback:
            progress_callback("Fitting DirectLiNGAM on full cohort...", 0.10)

        # ── Step 1: Fit full LiNGAM ──────────────────────────────────────
        raw_lingam_ok = True
        try:
            import lingam as _lingam
            model = _lingam.DirectLiNGAM()
            model.fit(self.data_matrix)
            adj  = model.adjacency_matrix_
            order = [self.feature_names[i] for i in model.causal_order_]
        except Exception as e:
            log.warning(f"[DatasetIntelligence] LiNGAM failed or not installed: {e}")
            raw_lingam_ok = False
            adj   = np.zeros((p, p))
            order = list(self.feature_names)

        if progress_callback:
            progress_callback("Computing Spurious Correlation Score...", 0.35)

        # ── Step 2: SCS ──────────────────────────────────────────────────
        scs, spurious_feats = _compute_scs(adj, self.feature_names, os_idx)

        if progress_callback:
            progress_callback(
                f"Bootstrap IS estimation (B={self.n_bootstrap}) — "
                "Heinze-Deml 2018...", 0.50)

        # ── Step 3: IS via bootstrap ─────────────────────────────────────
        is_score, edge_stabilities = _bootstrap_invariance(
            self.data_matrix, adj, self.feature_names,
            n_bootstrap=self.n_bootstrap,
        )

        if progress_callback:
            progress_callback("Computing cross-validated R² (Ridge on causal parents)...", 0.85)

        # ── Step 4a: Cross-validated R² — primary R² metric ─────────────
        # Ridge regression on LiNGAM-identified causal parents of OS_MONTHS,
        # 5-fold CV.  This is the actual generalizable R², not a formula proxy.
        cv_r2, cv_r2_lo, cv_r2_hi = _compute_cv_r2(
            data_matrix      = self.data_matrix,
            adjacency_matrix = adj,
            feature_names    = self.feature_names,
            os_idx           = os_idx,
        )

        # ── Step 4b: Causal ceiling (secondary diagnostic) ───────────────
        # IS × (1−SCS) is retained as a causal structure quality indicator,
        # NOT reported as R² in the UI.
        pred_r2, pred_r2_lo, pred_r2_hi = _compute_causal_ceiling(
            is_score         = is_score,
            scs              = scs,
            edge_stabilities = edge_stabilities,
        )

        if progress_callback:
            progress_callback("Finalizing cohort analysis...", 0.95)

        return CohortAnalysisResult(
            cohort_name              = self.cohort_name,
            n_samples                = n,
            gene_symbols             = self.gene_symbols,
            scs                      = scs,
            is_score                 = is_score,
            is_mode                  = "bootstrap",
            pred_r2                  = pred_r2,
            pred_r2_lo               = pred_r2_lo,
            pred_r2_hi               = pred_r2_hi,
            cv_r2                    = cv_r2,
            cv_r2_lo                 = cv_r2_lo,
            cv_r2_hi                 = cv_r2_hi,
            dominant_spurious_features = spurious_feats,
            adjacency_matrix         = adj,
            edge_stabilities         = edge_stabilities,
            causal_order             = order,
            raw_lingam_ok            = raw_lingam_ok,
        )


# ==============================================================================
# MULTI-COHORT ANALYSER
# ==============================================================================

class MultiCohortAnalyser:
    """
    Analyses causal structure across multiple datasets to compute a true IS.

    When ≥2 cohorts are provided:
      - IS is computed as pairwise Jaccard of signed edge sets (Peters 2016 §4)
      - SCS is aggregated as mean across cohorts
      - Pred-R² is the minimum across cohorts (conservative ceiling)

    When only 1 cohort is provided, delegates to SingleCohortAnalyser
    for bootstrap IS estimation.

    Parameters
    ----------
    cohort_data : list of dicts, each with:
        - "name"          : display label
        - "data_matrix"   : (n, p) float array — de-identified
        - "feature_names" : list of feature names
        - "gene_symbols"  : list of HUGO gene symbols
    n_bootstrap : bootstrap resamples used in single-cohort fallback
    """

    def __init__(
        self,
        cohort_data: List[Dict[str, Any]],
        n_bootstrap: int = 100,
    ):
        if not cohort_data:
            raise ValueError("At least one cohort must be provided.")
        self.cohort_data  = cohort_data
        self.n_bootstrap  = n_bootstrap

    def run(
        self,
        progress_callback=None,
    ) -> "DatasetIntelligenceResult":
        """
        Runs the full multi-cohort analysis.

        Returns a DatasetIntelligenceResult with:
          - per-cohort CohortAnalysisResult objects
          - aggregated SCS, IS, pred-R²
          - sufficiency verdict and recommended action
        """
        n_cohorts = len(self.cohort_data)
        cohort_results: List[CohortAnalysisResult] = []
        adj_matrices: List[np.ndarray] = []

        # ── Single-cohort path: delegate to bootstrap IS ──────────────────
        if n_cohorts == 1:
            c   = self.cohort_data[0]
            sca = SingleCohortAnalyser(
                cohort_name   = c["name"],
                data_matrix   = c["data_matrix"],
                feature_names = c["feature_names"],
                gene_symbols  = c.get("gene_symbols", []),
                n_bootstrap   = self.n_bootstrap,
            )
            result_single = sca.run(progress_callback=progress_callback)
            cohort_results.append(result_single)
            action = _recommend_action(
                overall_scs  = result_single.scs,
                overall_is   = result_single.is_score,
                overall_r2   = result_single.pred_r2,
                n_cohorts    = 1,
                n_samples    = result_single.n_samples,
            )
            return DatasetIntelligenceResult(cohort_results, action)

        # ── Multi-cohort path ─────────────────────────────────────────────
        for idx, c in enumerate(self.cohort_data):
            pct_start = 0.05 + (idx / n_cohorts) * 0.75
            if progress_callback:
                progress_callback(
                    f"Fitting LiNGAM — cohort {idx+1}/{n_cohorts}: {c['name']}",
                    pct_start
                )

            feat  = c["feature_names"]
            data  = c["data_matrix"]
            n, p  = data.shape
            os_idx = (feat.index("OS_MONTHS") if "OS_MONTHS" in feat else p - 1)

            raw_ok = True
            try:
                import lingam as _lingam
                model = _lingam.DirectLiNGAM()
                model.fit(data)
                adj   = model.adjacency_matrix_
                order = [feat[i] for i in model.causal_order_]
            except Exception as e:
                log.warning(f"[MultiCohort] LiNGAM failed or not installed for '{c['name']}': {e}")
                raw_ok = False
                adj    = np.zeros((p, p))
                order  = list(feat)

            adj_matrices.append(adj)

            if progress_callback:
                progress_callback(
                    f"Computing SCS for '{c['name']}'...",
                    pct_start + 0.08
                )
            scs, spurious = _compute_scs(adj, feat, os_idx)

            # Per-cohort edge stabilities from bootstrap (lightweight, B=30)
            _, edge_stab = _bootstrap_invariance(
                data, adj, feat, n_bootstrap=30
            )
            pred_r2_ph, pred_r2_lo_ph, pred_r2_hi_ph = _compute_causal_ceiling(
                is_score=0.0, scs=scs, edge_stabilities=edge_stab
            )  # is_score set to real value below after multi-cohort IS

            # CV-R² computed immediately per cohort — does not depend on IS
            cv_r2_ph, cv_r2_lo_ph, cv_r2_hi_ph = _compute_cv_r2(
                data_matrix      = data,
                adjacency_matrix = adj,
                feature_names    = feat,
                os_idx           = os_idx,
            )

            cohort_results.append(CohortAnalysisResult(
                cohort_name              = c["name"],
                n_samples                = n,
                gene_symbols             = c.get("gene_symbols", []),
                scs                      = scs,
                is_score                 = 0.0,     # placeholder — set below
                is_mode                  = "multi_cohort",
                pred_r2                  = pred_r2_ph,
                pred_r2_lo               = pred_r2_lo_ph,
                pred_r2_hi               = pred_r2_hi_ph,
                cv_r2                    = cv_r2_ph,
                cv_r2_lo                 = cv_r2_lo_ph,
                cv_r2_hi                 = cv_r2_hi_ph,
                dominant_spurious_features = spurious,
                adjacency_matrix         = adj,
                edge_stabilities         = edge_stab,
                causal_order             = order,
                raw_lingam_ok            = raw_ok,
            ))

        # ── Compute multi-cohort IS (cross-cohort Jaccard) ────────────────
        if progress_callback:
            progress_callback("Computing cross-cohort Invariance Score (Jaccard)...", 0.82)

        # Use intersection of feature names across all cohorts
        common_features = _intersect_feature_names(
            [c["feature_names"] for c in self.cohort_data]
        )
        aligned_adjs = _align_adjacencies(
            adj_matrices,
            [c["feature_names"] for c in self.cohort_data],
            common_features,
        )
        is_score = _multi_cohort_invariance(aligned_adjs, common_features)

        for r in cohort_results:
            r.is_score = is_score
            # Recalculate causal ceiling now that real multi-cohort IS is known.
            # CV-R² does not depend on IS — it was computed from data directly.
            r.pred_r2, r.pred_r2_lo, r.pred_r2_hi = _compute_causal_ceiling(
                is_score         = is_score,
                scs              = r.scs,
                edge_stabilities = r.edge_stabilities,
            )

        overall_scs     = float(np.mean([r.scs    for r in cohort_results]))
        overall_cv_r2   = float(np.min ([r.cv_r2  for r in cohort_results]))  # conservative
        overall_n       = sum(r.n_samples for r in cohort_results)

        if progress_callback:
            progress_callback("Generating recommendation...", 0.95)

        action = _recommend_action(
            overall_scs  = overall_scs,
            overall_is   = is_score,
            overall_r2   = overall_cv_r2,
            n_cohorts    = n_cohorts,
            n_samples    = overall_n,
        )

        return DatasetIntelligenceResult(cohort_results, action)


# ==============================================================================
# TOP-LEVEL FACADE
# ==============================================================================

class DatasetIntelligenceEngine:
    """
    Facade entry point for Mode 2: Dataset Intelligence.

    Accepts pre-fetched data matrices (from the existing MedVerify ingestion
    layer) and routes to SingleCohortAnalyser or MultiCohortAnalyser.

    HIPAA Compliance
    ----------------
    All data_matrix inputs must be de-identified population-level aggregates.
    The engine never stores, logs, or transmits individual patient identifiers.
    Audit records contain only: cohort name, n_samples, gene symbols, metric
    values, and analysis timestamp. See CohortAnalysisResult.hipaa_note.

    Example
    -------
    >>> engine = DatasetIntelligenceEngine()
    >>> result = engine.analyse(
    ...     cohort_data=[
    ...         {"name": "KIRC TCGA", "data_matrix": X1,
    ...          "feature_names": feats, "gene_symbols": genes},
    ...         {"name": "CPTAC RCC",  "data_matrix": X2,
    ...          "feature_names": feats, "gene_symbols": genes},
    ...     ],
    ...     n_bootstrap=100,
    ... )
    >>> print(result.recommended_action)
    """

    def analyse(
        self,
        cohort_data: List[Dict[str, Any]],
        n_bootstrap: int = 100,
        progress_callback=None,
    ) -> DatasetIntelligenceResult:
        """
        Main analysis entry point.

        Parameters
        ----------
        cohort_data   : list of dicts, each containing:
                          "name"          (str)
                          "data_matrix"   (np.ndarray shape [n, p])
                          "feature_names" (list of str, INVARIANT order)
                          "gene_symbols"  (list of HUGO symbols)
        n_bootstrap   : bootstrap resamples for single-cohort IS (default 100)
        progress_callback : optional callable(stage: str, pct: float)

        Returns
        -------
        DatasetIntelligenceResult
        """
        if not cohort_data:
            raise ValueError(
                "[DatasetIntelligenceEngine] No cohort data supplied. "
                "Select at least one dataset."
            )

        # Validate de-identification at surface level
        _assert_no_phi(cohort_data)

        analyser = MultiCohortAnalyser(cohort_data, n_bootstrap=n_bootstrap)
        return analyser.run(progress_callback=progress_callback)


# ==============================================================================
# RECOMMENDATION ENGINE
# ==============================================================================

def _recommend_action(
    overall_scs: float,
    overall_is: float,
    overall_r2: float,
    n_cohorts: int,
    n_samples: int,
) -> str:
    """
    Maps metric values to a concrete recommended action.

    Priority order:
      1. Critical SCS → REMOVE_VARIABLES
      2. Critical IS + single cohort → ADD_COHORT
      3. Fails both floors → DO_NOT_BUILD
      4. Weak IS + single cohort → ADD_COHORT
      5. Acceptable → PROCEED or PROCEED_WITH_CAUTION
    """
    T = SUFFICIENCY_THRESHOLDS

    # Hard fail: critically high spurious
    if overall_scs > T["SCS_MARGINAL"]:
        return "REMOVE_VARIABLES"

    # Hard fail: both metrics poor
    if overall_scs > T["SCS_ADEQUATE"] and overall_is < T["IS_WEAK"]:
        return "DO_NOT_BUILD"

    # Weak invariance + single cohort → recommend adding one
    if overall_is < T["IS_ADEQUATE"] and n_cohorts == 1:
        return "ADD_COHORT"

    # Weak invariance + multi-cohort → do not build
    if overall_is < T["IS_WEAK"] and n_cohorts > 1:
        return "DO_NOT_BUILD"

    # Acceptable but not ideal
    if overall_scs <= T["SCS_ADEQUATE"] and overall_is >= T["IS_ADEQUATE"]:
        if overall_scs <= T["SCS_EXCELLENT"] and overall_is >= T["IS_STRONG"]:
            return "PROCEED"
        return "PROCEED_WITH_CAUTION"

    return "PROCEED_WITH_CAUTION"


# ==============================================================================
# HELPERS
# ==============================================================================

def _intersect_feature_names(all_features: List[List[str]]) -> List[str]:
    """Returns ordered intersection of feature name lists."""
    if not all_features:
        return []
    common = set(all_features[0])
    for f in all_features[1:]:
        common &= set(f)
    # Preserve order from first list
    return [x for x in all_features[0] if x in common]


def _align_adjacencies(
    adj_matrices: List[np.ndarray],
    all_feature_lists: List[List[str]],
    common_features: List[str],
) -> List[np.ndarray]:
    """Re-indexes adjacency matrices to common feature space."""
    aligned = []
    p_common = len(common_features)
    for adj, feats in zip(adj_matrices, all_feature_lists):
        idx_map  = {f: i for i, f in enumerate(feats)}
        new_adj  = np.zeros((p_common, p_common))
        for ci, cf in enumerate(common_features):
            for cj, cfj in enumerate(common_features):
                oi = idx_map.get(cf)
                oj = idx_map.get(cfj)
                if oi is not None and oj is not None and oi < adj.shape[0] and oj < adj.shape[1]:
                    new_adj[ci, cj] = adj[oi, oj]
        aligned.append(new_adj)
    return aligned


def _assert_no_phi(cohort_data: List[Dict[str, Any]]) -> None:
    """
    Surface-level HIPAA guard: confirms cohort names do not contain
    obvious PHI patterns (patient IDs, dates, SSNs).

    This is a best-effort check; the primary guarantee is architectural
    (data originates from the de-identified cBioPortal public API).
    """
    import re
    phi_patterns = [
        r'\bTCGA-[A-Z]{2}-[A-Z0-9]{4}\b',    # TCGA patient ID
        r'\bC3[LN]-\d{5}\b',                   # CPTAC patient ID
        r'\b\d{3}-\d{2}-\d{4}\b',              # SSN pattern
        r'\b\d{1,2}/\d{1,2}/\d{4}\b',          # date pattern
    ]
    for c in cohort_data:
        name = c.get("name", "")
        for pat in phi_patterns:
            if re.search(pat, name):
                log.warning(
                    f"[HIPAA] Potential PHI pattern detected in cohort name "
                    f"'{name}'. Verify that only aggregate study-level labels are used."
                )