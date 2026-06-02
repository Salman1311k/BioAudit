# ==============================================================================
# MedVerify AI — Clinical Generalizability Metrics
# Module: metrics/clinical_generalizability.py
#
# REPLACES: The invalid calibration proxy that correlated OS_MONTHS against
#           adjacency matrix column sums. That proxy is not clinically
#           meaningful — it correlates a survival outcome against a graph
#           structure summary statistic that lives in a completely different
#           mathematical space.
#
# WHAT WE ACTUALLY WANT TO KNOW
# ==============================
# "Does the causal ordering implied by the training adjacency matrix
#  predict patient survival in an independent external cohort?"
#
# This is the clinically meaningful generalizability claim. If the causal
# structure learned on KIRC (kidney clear cell) can rank patients by
# survival risk on an independent KIRP (kidney papillary) cohort, that is
# evidence of genuine biological signal transfer.
#
# METRICS IMPLEMENTED
# ===================
#
# 1. CONCORDANCE INDEX TRANSFER (c-index)
#    The c-index (Harrell's C) measures whether patients with higher
#    model-derived risk scores tend to die sooner.
#    Training: compute risk score R_i = Σ_j |A_train[j,i]| × x_ij
#              (sum of incoming causal influence weighted by expression)
#    External: apply the same risk scoring to external cohort patients,
#              then compute c-index against OS_MONTHS (and OS_STATUS if available).
#    C-index = 0.5: random (no prognostic value)
#    C-index > 0.7: clinically useful prognostic signal
#    REFERENCE: Harrell et al. (1996), Statistics in Medicine 15:361-387
#
# 2. SURVIVAL RANKING PRESERVATION (Spearman rank correlation)
#    Spearman correlation between:
#      - Risk scores derived from training adjacency matrix applied to external data
#      - OS_MONTHS (longer survival = lower risk)
#    This is a continuous analogue of c-index, simpler to compute and
#    complementary: c-index is pairwise, Spearman is global ranking.
#
# 3. BRIER SCORE TRANSFER
#    At a fixed time point t* (default: median OS_MONTHS of external cohort),
#    computes the Brier score of the causal-structure-derived risk predictions.
#    Brier = mean((predicted_survival_prob - I(T > t*))²)
#    Range [0, 1]. Lower is better. Brier = 0.25 is the null model (constant 0.5).
#    Requires OS_STATUS to be available.
#
# 4. CALIBRATION SLOPE AND INTERCEPT
#    Fits a logistic regression: logit(P(death)) ~ risk_score
#    Calibration slope ≈ 1.0: well-calibrated
#    Calibration slope > 1.0: over-confident (too extreme predictions)
#    Calibration slope < 1.0: under-confident (predictions too close to mean)
#    REFERENCE: Van Calster et al. (2019), BMJ 374
#
# 5. INTEGRATED CALIBRATION DEGRADATION INDEX (ICDI)
#    Measures how much the causal model's calibration degrades from training
#    to external cohort. Requires a training c-index baseline.
#    ICDI = c_index_external / c_index_training_baseline
#    ICDI ≈ 1.0: calibration preserved
#    ICDI < 0.7: significant calibration degradation
#
# RISK SCORING FROM CAUSAL ADJACENCY MATRIX
# ==========================================
# The risk score for patient i is derived from the training adjacency matrix:
#
#   R_i = Σ_j |A_train[j, target_col]| × x_{ij}
#
# Where:
#   A_train[j, target_col]: causal influence of gene j on OS_MONTHS (target)
#   x_{ij}: expression of gene j in patient i
#   target_col: column index of OS_MONTHS in the feature panel
#
# This produces a patient-level risk score from the causal graph structure —
# the higher the summed causal influence on the survival target, the higher
# the predicted risk.
#
# IMPORTANT SCIENTIFIC CONSTRAINTS
# ==================================
# 1. We do NOT claim this is a validated clinical risk score.
#    Language: "causal-structure-derived risk ranking" not "clinical risk score".
# 2. C-index > 0.7 is a benchmark for research utility, not clinical deployment.
# 3. OS_MONTHS is used as a surrogate for mortality event time — always
#    acknowledge censoring limitations (simple c-index does not account for
#    censoring; use concordance from lifelines for censoring-aware computation).
# ==============================================================================

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy import stats as scipy_stats

log = logging.getLogger("MedVerify.ClinicalGeneralizability")


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ClinicalGeneralizabilityResult:
    """
    Full output of the clinical generalizability assessment.

    Fields
    ------
    c_index : float
        Harrell's concordance index of causal-risk-score vs OS_MONTHS.
        [0, 1]. 0.5 = random, > 0.7 = clinically useful signal.
    c_index_pvalue : float
        Approximate p-value from Wilcoxon signed-rank test on concordant
        vs discordant pairs. p < 0.05 = significantly above random.
    survival_rank_spearman : float
        Spearman rank correlation: risk_score vs OS_MONTHS (negated).
        [−1, 1]. Higher = better rank preservation.
    survival_rank_pvalue : float
        p-value of Spearman correlation.
    brier_score : Optional[float]
        Brier score at t*. None if OS_STATUS unavailable.
    brier_null : float
        Brier score of null model (constant 0.5 prediction). For reference.
    brier_skill : Optional[float]
        Brier skill score: 1 − brier/brier_null. > 0 = better than null.
    calibration_slope : Optional[float]
        Logistic regression slope of logit(P) ~ risk_score. None if
        OS_STATUS unavailable or insufficient events.
    calibration_intercept : Optional[float]
        Logistic regression intercept.
    icdi : Optional[float]
        Integrated Calibration Degradation Index. None if no training baseline.
    n_patients : int
        External cohort patients used.
    n_with_os_status : int
        Patients with available OS_STATUS.
    t_star : Optional[float]
        Time point used for Brier score (median OS_MONTHS of external).
    generalizability_class : str
        "STRONG" | "MODERATE" | "WEAK" | "INSUFFICIENT_DATA"
    n_active_causal_edges : int
        Number of active edges in the training adjacency matrix used for
        risk scoring.
    risk_score_range : Tuple[float, float]
        (min, max) of computed risk scores in external cohort.
    """
    c_index: float
    c_index_pvalue: float
    survival_rank_spearman: float
    survival_rank_pvalue: float
    brier_score: Optional[float]
    brier_null: float
    brier_skill: Optional[float]
    calibration_slope: Optional[float]
    calibration_intercept: Optional[float]
    icdi: Optional[float]
    n_patients: int
    n_with_os_status: int
    t_star: Optional[float]
    generalizability_class: str
    n_active_causal_edges: int
    risk_score_range: Tuple[float, float]
    causal_risk_scores: List[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        import dataclasses
        d = dataclasses.asdict(self)
        d["risk_score_range"] = list(d["risk_score_range"])
        return d


# ---------------------------------------------------------------------------
# Main implementation
# ---------------------------------------------------------------------------

class ClinicalGeneralizabilityAssessor:
    """
    Assesses whether the causal structure learned on the training cohort
    produces prognostically useful risk scores in an external cohort.

    Parameters
    ----------
    A_train : np.ndarray, shape (p, p)
        Training cohort adjacency matrix (DirectLiNGAM output).
    feature_names : list of str
        Feature names corresponding to matrix columns/rows.
    threshold : float
        Coefficient magnitude threshold for active edges.
    training_c_index : float, optional
        C-index achieved on the training cohort (for ICDI computation).
        Pass None if unavailable.

    Usage
    -----
        assessor = ClinicalGeneralizabilityAssessor(
            A_train        = engine.adj_matrix,
            feature_names  = engine.feature_names,
            threshold      = engine.threshold,
            training_c_index = 0.72,
        )
        result = assessor.assess(df_external)
        print(result.c_index)
        print(result.brier_skill)
    """

    OS_MONTHS_KEY  = "OS_MONTHS"
    OS_STATUS_KEY  = "OS_STATUS"

    def __init__(
        self,
        A_train: np.ndarray,
        feature_names: List[str],
        threshold: float = 0.05,
        training_c_index: Optional[float] = None,
    ):
        self.A_train          = np.array(A_train, dtype=float)
        self.feature_names    = feature_names
        self.threshold        = threshold
        self.training_c_index = training_c_index

        # Identify target column (OS_MONTHS is the survival endpoint)
        if self.OS_MONTHS_KEY in feature_names:
            self.target_col = feature_names.index(self.OS_MONTHS_KEY)
        else:
            self.target_col = None
            log.warning(
                "[ClinGen] OS_MONTHS not found in feature_names. "
                "Risk scoring will use all features."
            )

        # Compute causal weights from training adjacency matrix
        # w_j = sum of |incoming edges to OS_MONTHS| × coefficient magnitude
        if self.target_col is not None:
            self._causal_weights = np.abs(self.A_train[:, self.target_col])
        else:
            # Fallback: use column sum as proxy weight
            self._causal_weights = np.abs(self.A_train).sum(axis=0)

        self._n_active_edges = int(
            (np.abs(self.A_train) >= self.threshold).sum()
            - np.diag(np.abs(self.A_train) >= self.threshold).sum()
        )

    def assess(
        self,
        df_external: "pd.DataFrame",
        t_star: Optional[float] = None,
    ) -> ClinicalGeneralizabilityResult:
        """
        Runs the full generalizability assessment on the external cohort.

        Parameters
        ----------
        df_external : pd.DataFrame
            Must contain columns matching feature_names, plus OS_MONTHS.
            OS_STATUS (0/1 binary) is required for Brier score and
            calibration slope. If absent, those metrics return None.
        t_star : float, optional
            Time point for Brier score computation (months). Defaults to
            median OS_MONTHS of the external cohort.

        Returns
        -------
        ClinicalGeneralizabilityResult
        """
        import pandas as pd

        # ── Extract expression matrix ───────────────────────────────────────
        expr_cols = [f for f in self.feature_names
                     if f in df_external.columns
                     and f not in {self.OS_MONTHS_KEY, self.OS_STATUS_KEY}]

        if not expr_cols:
            log.error("[ClinGen] No feature columns found in df_external.")
            return self._insufficient_data_result(0)

        # Align weights to available expression columns
        available_idxs  = [self.feature_names.index(c) for c in expr_cols
                           if c in self.feature_names]
        weights_aligned = self._causal_weights[available_idxs]

        X = df_external[expr_cols].values.astype(float)
        # Replace NaN with column mean (conservative imputation)
        col_means = np.nanmean(X, axis=0)
        for j in range(X.shape[1]):
            X[np.isnan(X[:, j]), j] = col_means[j]

        n_patients = X.shape[0]
        if n_patients < 10:
            log.warning(f"[ClinGen] Insufficient patients: n={n_patients} < 10.")
            return self._insufficient_data_result(n_patients)

        # ── Compute causal risk scores ──────────────────────────────────────
        # R_i = Σ_j w_j × x_ij  (weighted sum of expression by causal influence)
        if weights_aligned.sum() < 1e-9:
            # No active causal connections to OS_MONTHS — use equal weights
            log.warning(
                "[ClinGen] No active causal edges to OS_MONTHS target. "
                "Falling back to equal-weight risk scoring."
            )
            risk_scores = X.mean(axis=1)
        else:
            risk_scores = X @ weights_aligned

        risk_min = float(risk_scores.min())
        risk_max = float(risk_scores.max())

        # ── OS_MONTHS ────────────────────────────────────────────────────────
        if self.OS_MONTHS_KEY not in df_external.columns:
            log.error("[ClinGen] OS_MONTHS column missing from external cohort.")
            return self._insufficient_data_result(n_patients)

        os_months = df_external[self.OS_MONTHS_KEY].values.astype(float)
        valid_os  = ~np.isnan(os_months)
        if valid_os.sum() < 10:
            return self._insufficient_data_result(n_patients)

        rs_valid = risk_scores[valid_os]
        os_valid = os_months[valid_os]

        # ── METRIC 1: Concordance Index ──────────────────────────────────────
        # Use OS_STATUS for censoring-aware concordance if available.
        os_status_valid = None
        if self.OS_STATUS_KEY in df_external.columns:
            _st = df_external[self.OS_STATUS_KEY].values.astype(float)
            os_status_valid = _st[valid_os]

        c_index, c_pvalue = self._concordance_index(
            rs_valid, os_valid, event_observed=os_status_valid
        )

        # ── METRIC 2: Survival Rank Spearman ─────────────────────────────────
        # Negate OS_MONTHS because higher risk → shorter survival
        scc_result = scipy_stats.spearmanr(rs_valid, -os_valid)
        spearman   = float(scc_result.statistic)
        spearman_p = float(scc_result.pvalue)

        # ── METRIC 3-5: Brier + Calibration (require OS_STATUS) ─────────────
        brier        = None
        brier_null   = 0.25   # null model (constant p=0.5)
        brier_skill  = None
        cal_slope    = None
        cal_intercept = None
        n_os_status  = 0

        if self.OS_STATUS_KEY in df_external.columns:
            os_status  = df_external[self.OS_STATUS_KEY].values.astype(float)
            valid_both = valid_os & ~np.isnan(os_status)
            n_os_status = int(valid_both.sum())

            if n_os_status >= 20 and os_status[valid_both].sum() >= 5:
                rs_b  = risk_scores[valid_both]
                os_b  = os_months[valid_both]
                st_b  = os_status[valid_both]

                t_star_used = t_star if t_star is not None else float(np.median(os_b))

                # Brier score at t*
                brier, brier_null = self._brier_score(rs_b, os_b, st_b, t_star_used)
                brier_skill = float(1.0 - brier / brier_null) if brier_null > 0 else None

                # Calibration slope
                cal_slope, cal_intercept = self._calibration_slope(rs_b, st_b)
            else:
                t_star_used = None
                log.warning(
                    f"[ClinGen] Insufficient OS_STATUS events for Brier/calibration "
                    f"(n_valid={n_os_status})."
                )
        else:
            t_star_used = None

        # ── METRIC 5: ICDI ───────────────────────────────────────────────────
        icdi = None
        if self.training_c_index is not None and self.training_c_index > 0:
            icdi = round(c_index / self.training_c_index, 4)

        # ── GENERALIZABILITY CLASSIFICATION ──────────────────────────────────
        if c_index >= 0.70 and spearman >= 0.40:
            g_class = "STRONG"
        elif c_index >= 0.60 or spearman >= 0.25:
            g_class = "MODERATE"
        else:
            g_class = "WEAK"

        result = ClinicalGeneralizabilityResult(
            c_index                 = round(c_index, 4),
            c_index_pvalue          = round(c_pvalue, 6),
            survival_rank_spearman  = round(spearman, 4),
            survival_rank_pvalue    = round(spearman_p, 6),
            brier_score             = round(brier, 4) if brier is not None else None,
            brier_null              = round(brier_null, 4),
            brier_skill             = round(brier_skill, 4) if brier_skill is not None else None,
            calibration_slope       = round(cal_slope, 4) if cal_slope is not None else None,
            calibration_intercept   = round(cal_intercept, 4) if cal_intercept is not None else None,
            icdi                    = icdi,
            n_patients              = n_patients,
            n_with_os_status        = n_os_status,
            t_star                  = round(t_star_used, 2) if t_star_used is not None else None,
            generalizability_class  = g_class,
            n_active_causal_edges   = self._n_active_edges,
            risk_score_range        = (round(risk_min, 4), round(risk_max, 4)),
            causal_risk_scores      = [round(float(s), 6) for s in risk_scores],
        )

        log.info(
            f"[ClinGen] c-index={c_index:.4f}(p={c_pvalue:.4f}), "
            f"spearman={spearman:.4f}, brier={brier}, "
            f"brier_skill={brier_skill}, class={g_class}"
        )
        return result

    # ------------------------------------------------------------------
    # Statistical implementations
    # ------------------------------------------------------------------

    @staticmethod
    def _concordance_index(
        risk_scores: np.ndarray,
        os_months: np.ndarray,
        event_observed: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        """
        Computes Harrell's C-index using lifelines (censoring-aware).

        Uses lifelines.statistics.concordance_index(), which correctly handles
        censored observations — censored patients contribute to comparable pairs
        only when their censoring time is strictly greater than the other
        patient's event time. This is the standard used in published survival
        benchmarks (Harrell et al. 1996, Statistics in Medicine 15:361-387).

        Parameters
        ----------
        risk_scores : np.ndarray
            Higher score = higher predicted risk (shorter survival).
        os_months : np.ndarray
            Observed survival or censoring time in months.
        event_observed : np.ndarray, optional
            Binary array: 1 = event occurred (death), 0 = censored.
            If None, all patients are treated as uncensored (conservative
            fallback — appropriate only when OS_STATUS is unavailable).

        Returns
        -------
        (c_index, p_value)
            p_value: two-sided test of H0: C = 0.5, using normal approximation
            on the concordance statistic SE.
        """
        n = len(risk_scores)
        if n < 2:
            return 0.5, 1.0

        try:
            from lifelines.statistics import concordance_index as lifelines_ci

            if event_observed is not None:
                # Censoring-aware: the standard Harrell C-index
                c_index = float(lifelines_ci(
                    event_times     = os_months,
                    predicted_scores = risk_scores,   # higher = higher risk
                    event_observed  = event_observed,
                ))
            else:
                # No OS_STATUS available — treat all as events (uncensored fallback)
                log.warning(
                    "[ClinGen] OS_STATUS not available — computing uncensored C-index. "
                    "This overestimates concordance on cohorts with censored patients."
                )
                c_index = float(lifelines_ci(
                    event_times      = os_months,
                    predicted_scores = risk_scores,
                ))
        except Exception as _e:
            # lifelines unavailable or failed — fall back to vectorized pairwise
            log.warning(
                f"[ClinGen] lifelines concordance_index failed ({_e}). "
                "Falling back to uncensored pairwise C-index."
            )
            idx_i, idx_j = np.triu_indices(min(n, 500), k=1)
            if n > 500:
                rng = np.random.RandomState(42)
                sample = rng.choice(n, 500, replace=False)
                r_s = risk_scores[sample]
                t_s = os_months[sample]
            else:
                r_s, t_s = risk_scores, os_months
                idx_i, idx_j = np.triu_indices(n, k=1)

            r_i, r_j = r_s[idx_i], r_s[idx_j]
            t_i, t_j = t_s[idx_i], t_s[idx_j]
            comparable = t_i != t_j
            if comparable.sum() == 0:
                return 0.5, 1.0
            r_i, r_j = r_i[comparable], r_j[comparable]
            t_i, t_j = t_i[comparable], t_j[comparable]
            conc  = float(np.sum((r_i > r_j) == (t_i < t_j)))
            disc  = float(np.sum((r_i > r_j) == (t_i > t_j)))
            tied  = float(np.sum(r_i == r_j))
            c_index = float(np.clip(
                (conc + 0.5 * tied) / (conc + disc + tied + 1e-9), 0.0, 1.0
            ))

        c_index = float(np.clip(c_index, 0.0, 1.0))

        # p-value: two-sided normal approximation, H0: C = 0.5
        n_eff   = n * (n - 1) // 2          # comparable pairs upper bound
        se      = float(np.sqrt(c_index * (1 - c_index) / max(n_eff, 1)))
        z       = (c_index - 0.5) / (se + 1e-9)
        p_value = float(2 * (1 - scipy_stats.norm.cdf(abs(z))))

        return c_index, p_value

    @staticmethod
    def _brier_score(
        risk_scores: np.ndarray,
        os_months: np.ndarray,
        os_status: np.ndarray,
        t_star: float,
    ) -> Tuple[float, float]:
        """
        Computes Brier score at time t_star.

        P(T ≤ t*) estimated by sigmoid(risk_score) after min-max scaling.
        Outcome Y_i = I(event before t*): 1 if died before t*, 0 otherwise.

        Brier = mean((P_i - Y_i)²)
        Null Brier (constant P=0.5): 0.25

        Returns (brier, null_brier).
        """
        # Binary outcome: did the event occur before t*?
        Y = ((os_months <= t_star) & (os_status == 1)).astype(float)

        if Y.sum() < 2 or (1 - Y).sum() < 2:
            # Degenerate outcome — cannot compute meaningful Brier score
            return 0.25, 0.25

        # Min-max scale risk scores to [0, 1] → P(event before t*)
        rs_min, rs_max = risk_scores.min(), risk_scores.max()
        if rs_max - rs_min < 1e-9:
            pred_prob = np.full_like(risk_scores, 0.5)
        else:
            pred_prob = (risk_scores - rs_min) / (rs_max - rs_min)

        brier      = float(np.mean((pred_prob - Y) ** 2))
        brier_null = float(np.mean((0.5 - Y) ** 2))

        return brier, brier_null

    @staticmethod
    def _calibration_slope(
        risk_scores: np.ndarray,
        os_status: np.ndarray,
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Fits logistic regression logit(P(death)) ~ risk_score and returns
        (slope, intercept).

        Slope ≈ 1.0: well-calibrated.
        Slope > 1.0: over-confident.
        Slope < 1.0: under-confident.

        Uses scipy logistic regression (manual implementation to avoid
        sklearn dependency).
        """
        from scipy.special import expit, logit

        Y = os_status.astype(float)
        if Y.sum() < 5 or (1 - Y).sum() < 5:
            return None, None

        # Standardize risk scores for numerical stability
        rs_std = (risk_scores - risk_scores.mean()) / (risk_scores.std() + 1e-9)

        # Fit logistic regression via scipy minimize
        from scipy.optimize import minimize

        def neg_log_likelihood(params):
            b0, b1 = params
            logits = b0 + b1 * rs_std
            probs  = expit(logits)
            probs  = np.clip(probs, 1e-9, 1 - 1e-9)
            return -np.sum(Y * np.log(probs) + (1 - Y) * np.log(1 - probs))

        result = minimize(
            neg_log_likelihood,
            x0     = [0.0, 0.0],
            method = "Nelder-Mead",
            options = {"maxiter": 500, "xatol": 1e-4, "fatol": 1e-4},
        )

        if result.success:
            intercept, slope = result.x
            return round(float(slope), 4), round(float(intercept), 4)
        else:
            return None, None

    def _insufficient_data_result(self, n: int) -> ClinicalGeneralizabilityResult:
        return ClinicalGeneralizabilityResult(
            c_index                 = 0.5,
            c_index_pvalue          = 1.0,
            survival_rank_spearman  = 0.0,
            survival_rank_pvalue    = 1.0,
            brier_score             = None,
            brier_null              = 0.25,
            brier_skill             = None,
            calibration_slope       = None,
            calibration_intercept   = None,
            icdi                    = None,
            n_patients              = n,
            n_with_os_status        = 0,
            t_star                  = None,
            generalizability_class  = "INSUFFICIENT_DATA",
            n_active_causal_edges   = self._n_active_edges,
            risk_score_range        = (0.0, 0.0),
        )