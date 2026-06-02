# ==============================================================================
# MedVerify AI — Domain Shift Detector
# Module: harmonization/domain_shift.py
#
# SCIENTIFIC RATIONALE
# ====================
# Domain shift (also called dataset shift or covariate shift) occurs when
# P_train(X) ≠ P_ext(X). In genomics, common sources include:
#
#   - Platform effects: TCGA RNA-seq vs CPTAC proteomics vs microarray
#   - Batch effects: different sequencing centers, library prep protocols
#   - Population effects: different ethnicity distributions, institution biases
#   - Selection bias: clinical trial enrollment vs. real-world populations
#
# The previous implementation split the external cohort in half and compared
# halves — this tests NOTHING about domain shift. It measures within-cohort
# sampling noise.
#
# This module implements proper two-sample tests:
#   1. KS test: training quantile CDF vs. external empirical CDF
#   2. Wasserstein-1 distance (Earth Mover's): interpretable in expression units
#   3. MMD (optional): kernel-based, detects higher-order distributional shifts
#
# INTERPRETATION GUIDANCE
# =======================
# - KS p < 0.05: significant distributional shift (after Bonferroni correction
#   for the number of genes tested)
# - Wasserstein distance > 0.5 × training_std: practically significant shift
# - Aggregate shift score > 0.30: recommend ComBat harmonization before ERS
#
# REFERENCES
# ==========
# - Kouw & Loog (2019): "An introduction to domain adaptation and transfer
#   learning", arXiv:1812.11806
# - Johnson et al. (2007): "Adjusting batch effects in microarray expression
#   data using empirical Bayes methods (ComBat)", Biostatistics
# ==============================================================================

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as scipy_stats

from distribution_registry import (
    CohortDistributionManifest,
    GeneDistributionSnapshot,
)

log = logging.getLogger("MedVerify.DomainShift")


# ---------------------------------------------------------------------------
# Per-gene shift result
# ---------------------------------------------------------------------------

@dataclass
class GeneShiftResult:
    """
    Domain shift test results for a single gene.

    All tests compare the TRAINING distribution (from manifest) against
    the EXTERNAL cohort distribution (from the validation DataFrame).

    Fields
    ------
    gene : str
        Hugo gene symbol.
    n_training : int
        Training cohort sample count.
    n_external : int
        External cohort sample count.
    ks_statistic : float
        KS test D statistic [0, 1]. Higher = greater shift.
    ks_pvalue : float
        KS test p-value. p < bonferroni_threshold → significant shift.
    wasserstein : float
        Wasserstein-1 distance in raw expression units.
    wasserstein_normalized : float
        Wasserstein-1 distance normalized by training std.
        > 0.5 is a practical threshold for meaningful shift.
    mmd : Optional[float]
        Maximum Mean Discrepancy (None if compute_mmd=False).
    shift_flag : str
        "DRIFT" | "MARGINAL" | "OK" classification.
    training_mean, training_std : float
        Summary of training distribution for reporting.
    external_mean, external_std : float
        Summary of external distribution for reporting.
    mean_shift : float
        external_mean - training_mean (signed, in raw units).
    std_ratio : float
        external_std / training_std. > 1.5 or < 0.67 suggests dispersion shift.
    """
    gene: str
    n_training: int
    n_external: int
    ks_statistic: float
    ks_pvalue: float
    wasserstein: float
    wasserstein_normalized: float
    mmd: Optional[float]
    shift_flag: str
    training_mean: float
    training_std: float
    external_mean: float
    external_std: float
    mean_shift: float
    std_ratio: float


@dataclass
class CohortShiftReport:
    """
    Aggregate domain shift report for all tested genes.

    Fields
    ------
    training_cohort_id : str
        Study ID of the training cohort.
    external_cohort_id : str
        Study ID of the external cohort.
    n_genes_tested : int
        Number of genes with data in both cohorts.
    n_genes_drifted : int
        Genes flagged as DRIFT (after Bonferroni correction).
    n_genes_marginal : int
        Genes flagged as MARGINAL.
    aggregate_shift_score : float
        Mean normalized Wasserstein distance across all genes [0, ~∞].
        > 0.30 recommends harmonization.
    harmonization_recommended : bool
        True if aggregate_shift_score > 0.30 or >30% of genes drift.
    bonferroni_threshold : float
        Adjusted p-value threshold = 0.05 / n_genes_tested.
    gene_results : dict
        Mapping gene → GeneShiftResult dict (JSON-serializable).
    summary_table : list of dict
        Sorted (by shift severity) list of per-gene summary rows.
    harmonization_methods_suggested : list of str
        Ordered list of recommended harmonization approaches.
    """
    training_cohort_id: str
    external_cohort_id: str
    n_genes_tested: int
    n_genes_drifted: int
    n_genes_marginal: int
    aggregate_shift_score: float
    harmonization_recommended: bool
    bonferroni_threshold: float
    gene_results: Dict[str, dict] = field(default_factory=dict)
    summary_table: List[dict] = field(default_factory=list)
    harmonization_methods_suggested: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# MMD implementation
# ---------------------------------------------------------------------------

def _rbf_mmd(x: np.ndarray, y: np.ndarray, n_subsamples: int = 200) -> float:
    """
    Estimates Maximum Mean Discrepancy with RBF kernel.

    Uses the median heuristic for bandwidth selection (Gretton et al. 2012).
    Subsamples to at most n_subsamples per distribution for speed.

    MMD² ≈ 0 under H0 (same distribution). Values >> 0 indicate shift.
    We return MMD (not MMD²) for interpretability.

    Parameters
    ----------
    x : np.ndarray, shape (n,)
        Training distribution samples.
    y : np.ndarray, shape (m,)
        External distribution samples.
    n_subsamples : int
        Max samples to use from each distribution.

    Returns
    -------
    float
        MMD estimate (non-negative).
    """
    rng = np.random.RandomState(0)
    if len(x) > n_subsamples:
        x = x[rng.choice(len(x), n_subsamples, replace=False)]
    if len(y) > n_subsamples:
        y = y[rng.choice(len(y), n_subsamples, replace=False)]

    # Median heuristic bandwidth
    xy  = np.concatenate([x, y])
    dists = np.abs(xy[:, None] - xy[None, :]).ravel()
    sigma = float(np.median(dists[dists > 0])) if (dists > 0).any() else 1.0
    gamma = 1.0 / (2.0 * sigma ** 2 + 1e-12)

    def rbf_kernel(a, b):
        return np.exp(-gamma * (a[:, None] - b[None, :]) ** 2)

    Kxx = rbf_kernel(x, x)
    Kyy = rbf_kernel(y, y)
    Kxy = rbf_kernel(x, y)

    nx, ny = len(x), len(y)
    # Unbiased MMD² estimator
    mmd2 = (
        (Kxx.sum() - np.trace(Kxx)) / (nx * (nx - 1) + 1e-12)
        + (Kyy.sum() - np.trace(Kyy)) / (ny * (ny - 1) + 1e-12)
        - 2 * Kxy.mean()
    )
    return float(max(0.0, mmd2) ** 0.5)


# ---------------------------------------------------------------------------
# Main detector
# ---------------------------------------------------------------------------

class DomainShiftDetector:
    """
    Compares an external cohort against the stored training distribution
    manifest using KS, Wasserstein, and optionally MMD.

    This is the CORRECT replacement for the invalid within-cohort KS test.

    Usage
    -----
    At external validation time:

        manifest = CohortDistributionManifest.load("training_manifest.json")
        detector = DomainShiftDetector(manifest)
        report   = detector.compare(
            df_external    = df_ext,
            gene_symbols   = gene_symbols,
            external_cohort_id = "kirp_tcga",
            compute_mmd    = True,
        )

        # report.harmonization_recommended → bool
        # report.gene_results["VHL"]       → GeneShiftResult dict
        # report.aggregate_shift_score     → float

    Parameters
    ----------
    training_manifest : CohortDistributionManifest
        Saved at training time by TrainingDistributionRegistry.
    drift_ks_alpha : float
        Significance level for KS test BEFORE Bonferroni correction.
        Default 0.05. Bonferroni correction is applied automatically.
    wasserstein_threshold : float
        Normalized Wasserstein distance above which a gene is flagged
        DRIFT independent of KS result. Default 0.5 (half a training std).
    aggregate_shift_threshold : float
        Mean normalized Wasserstein above which harmonization is
        recommended at the cohort level. Default 0.30.
    """

    def __init__(
        self,
        training_manifest: CohortDistributionManifest,
        drift_ks_alpha: float = 0.05,
        wasserstein_threshold: float = 0.50,
        aggregate_shift_threshold: float = 0.30,
    ):
        self.manifest   = training_manifest
        self.alpha      = drift_ks_alpha
        self.w_thresh   = wasserstein_threshold
        self.agg_thresh = aggregate_shift_threshold

    def compare(
        self,
        df_external: "pd.DataFrame",
        gene_symbols: List[str],
        external_cohort_id: str = "external",
        compute_mmd: bool = False,
    ) -> CohortShiftReport:
        """
        Runs per-gene domain shift tests comparing the stored training
        distribution against the provided external cohort DataFrame.

        Parameters
        ----------
        df_external : pd.DataFrame
            Must contain columns for each gene in gene_symbols (expression
            values, same normalization as training).
        gene_symbols : list of str
            Gene panel to test.
        external_cohort_id : str
            Identifier for the external cohort (for reporting).
        compute_mmd : bool
            Whether to compute MMD (slower; ~200ms per gene).

        Returns
        -------
        CohortShiftReport
            Fully populated shift report.
        """
        bonferroni_threshold = self.alpha / max(len(gene_symbols), 1)
        gene_results: Dict[str, GeneShiftResult] = {}
        wasserstein_norms: List[float] = []

        for gene in gene_symbols:
            snap = self.manifest.get_snapshot(gene)
            if snap is None:
                log.warning(f"[DomainShift] No training snapshot for '{gene}' — skipping.")
                continue
            if gene not in df_external.columns:
                log.warning(f"[DomainShift] Gene '{gene}' not in external df — skipping.")
                continue

            ext_values = df_external[gene].dropna().values.astype(float)
            if len(ext_values) < 5:
                log.warning(f"[DomainShift] Gene '{gene}': n_ext={len(ext_values)} < 5, skipping.")
                continue

            # Reconstruct training CDF from stored quantiles
            training_quantile_values = np.array(snap.quantiles_100, dtype=float)

            # --- KS test: training CDF vs external empirical ---
            # We use the stored quantile grid as the "training sample" for the
            # two-sample KS test. This is valid: the quantile grid approximates
            # the training CDF with 101 support points.
            ks_stat, ks_pvalue = scipy_stats.ks_2samp(
                training_quantile_values, ext_values
            )

            # --- Wasserstein-1 distance ---
            # scipy's wasserstein_distance computes W1 between two 1-D distributions.
            wasserstein = float(
                scipy_stats.wasserstein_distance(training_quantile_values, ext_values)
            )
            training_std = snap.std if snap.std > 1e-9 else 1.0
            wasserstein_norm = wasserstein / training_std

            # --- MMD (optional) ---
            mmd = None
            if compute_mmd:
                mmd = _rbf_mmd(training_quantile_values, ext_values)

            # --- Classification ---
            ks_significant = ks_pvalue < bonferroni_threshold
            w_significant  = wasserstein_norm > self.w_thresh

            if ks_significant and w_significant:
                shift_flag = "DRIFT"
            elif ks_significant or w_significant:
                shift_flag = "MARGINAL"
            else:
                shift_flag = "OK"

            ext_mean = float(np.mean(ext_values))
            ext_std  = float(np.std(ext_values))

            result = GeneShiftResult(
                gene                   = gene,
                n_training             = snap.n,
                n_external             = len(ext_values),
                ks_statistic           = round(float(ks_stat), 4),
                ks_pvalue              = round(float(ks_pvalue), 6),
                wasserstein            = round(wasserstein, 4),
                wasserstein_normalized = round(wasserstein_norm, 4),
                mmd                    = round(mmd, 4) if mmd is not None else None,
                shift_flag             = shift_flag,
                training_mean          = round(snap.mean, 4),
                training_std           = round(training_std, 4),
                external_mean          = round(ext_mean, 4),
                external_std           = round(ext_std, 4),
                mean_shift             = round(ext_mean - snap.mean, 4),
                std_ratio              = round(ext_std / (training_std + 1e-12), 4),
            )

            gene_results[gene] = result
            wasserstein_norms.append(wasserstein_norm)

            log.info(
                f"[DomainShift] {gene}: KS={ks_stat:.3f}(p={ks_pvalue:.4f}), "
                f"W1={wasserstein:.3f}(norm={wasserstein_norm:.3f}), "
                f"flag={shift_flag}"
            )

        # --- Aggregate scoring ---
        n_drifted  = sum(1 for r in gene_results.values() if r.shift_flag == "DRIFT")
        n_marginal = sum(1 for r in gene_results.values() if r.shift_flag == "MARGINAL")
        agg_score  = float(np.mean(wasserstein_norms)) if wasserstein_norms else 0.0
        harm_recommended = (
            agg_score > self.agg_thresh
            or (len(gene_results) > 0 and n_drifted / len(gene_results) > 0.30)
        )

        # --- Harmonization suggestions ---
        suggestions = []
        if harm_recommended:
            mean_shifts = [abs(r.mean_shift) for r in gene_results.values()]
            std_ratios  = [r.std_ratio for r in gene_results.values()]
            has_location_shift = any(abs(r.mean_shift) > 0.5 * r.training_std
                                     for r in gene_results.values())
            has_scale_shift    = any(r.std_ratio > 1.5 or r.std_ratio < 0.67
                                     for r in gene_results.values())

            if has_location_shift and has_scale_shift:
                suggestions.append("ComBat harmonization (recommended for combined location+scale shift)")
            elif has_location_shift:
                suggestions.append("z-score cohort alignment (mean-centering per cohort)")
            elif has_scale_shift:
                suggestions.append("quantile normalization (scale normalization only)")

            suggestions.append("Inspect platform metadata — confirm RNA-seq vs microarray vs proteomics")

        # --- Summary table ---
        summary_table = [
            {
                "gene":                  r.gene,
                "shift_flag":            r.shift_flag,
                "ks_statistic":          r.ks_statistic,
                "ks_pvalue":             r.ks_pvalue,
                "wasserstein_norm":      r.wasserstein_normalized,
                "mean_shift":            r.mean_shift,
                "std_ratio":             r.std_ratio,
                "n_training":            r.n_training,
                "n_external":            r.n_external,
            }
            for r in sorted(
                gene_results.values(),
                key=lambda x: x.wasserstein_normalized,
                reverse=True
            )
        ]

        report = CohortShiftReport(
            training_cohort_id           = self.manifest.cohort_id,
            external_cohort_id           = external_cohort_id,
            n_genes_tested               = len(gene_results),
            n_genes_drifted              = n_drifted,
            n_genes_marginal             = n_marginal,
            aggregate_shift_score        = round(agg_score, 4),
            harmonization_recommended    = harm_recommended,
            bonferroni_threshold         = round(bonferroni_threshold, 6),
            gene_results                 = {g: vars(r) for g, r in gene_results.items()},
            summary_table                = summary_table,
            harmonization_methods_suggested = suggestions,
        )

        log.info(
            f"[DomainShift] Cohort shift report: "
            f"{n_drifted}/{len(gene_results)} genes drifted, "
            f"agg_score={agg_score:.3f}, "
            f"harmonization_recommended={harm_recommended}"
        )

        return report