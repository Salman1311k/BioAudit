# ==============================================================================
# MedVerify AI — Training Distribution Registry
# Module: harmonization/distribution_registry.py
#
# SCIENTIFIC RATIONALE
# ====================
# The original domain-shift detection split the external cohort in half and
# ran a KS test between halves. This tests within-cohort sample ordering
# noise, NOT domain shift. Domain shift is the distributional difference
# between the TRAINING cohort and the EXTERNAL cohort.
#
# To test this correctly, we must:
#   1. Save per-gene distribution summaries at TRAINING time.
#   2. At validation time, compare the external cohort against those saved
#      training distributions.
#
# This module implements Step 1: the TrainingDistributionRegistry.
#
# STATISTICAL METHODS USED
# ========================
# - KS divergence (Kolmogorov-Smirnov): nonparametric, sensitive to both
#   location and shape differences. p < 0.05 indicates significant shift.
# - Wasserstein-1 distance (Earth Mover's): measures the "work" required to
#   transform one distribution into another. Scale-sensitive — normalize by
#   training std before interpreting. W1 > 0.5 (in normalized units) is a
#   practical flagging threshold.
# - Maximum Mean Discrepancy (MMD, optional): kernel-based two-sample test.
#   More sensitive than KS for high-dimensional or multimodal distributions.
#   Uses RBF kernel with median heuristic for bandwidth selection.
#
# METRICS USED IN DOWNSTREAM VALIDATION
# ======================================
# - Spurious Correlation Score (SCS): fraction of prediction energy anchored
#   to causally active features. Penalises shortcuts that collapse on
#   distribution shift. Ref: Arjovsky et al. (2019 NeurIPS); Peters et al.
#   (2014 JMLR).
# - Invariance Score (IS): KS-based residual invariance. Multi-cohort path
#   uses pairwise KS across ≥2 environments. Single-cohort path uses
#   bootstrap subsampling to estimate IS. Ref: Peters, Bühlmann &
#   Meinshausen (2016 JRSS-B 78:5).
#
# NOTE: SD (Stability Deviation), SSI (Shortcut Sparing Index), and VR
#   (Variance Ratio) have been REMOVED from MedVerify entirely and replaced
#   by peer-reviewed SCS and IS per the v1.0 scientific standards update.
#
# HIPAA COMPLIANCE
# ================
# Raw patient-level data is NEVER stored in this registry.
# GeneDistributionSnapshot stores only per-gene aggregate statistics
# (mean, std, percentiles) computed over the cohort. No patient identifiers,
# clinical notes, dates of birth, or PHI of any kind are persisted here.
# This design satisfies HIPAA Safe Harbor de-identification (45 CFR §164.514(b)).
#
# REFERENCES
# ==========
# - Gretton et al. (2012): "A Kernel Two-Sample Test", JMLR.
# - Rabanser et al. (2019): "Failing Loudly: An Empirical Study of Methods
#   for Detecting Dataset Shift", NeurIPS.
# - Moreno-Torres et al. (2012): "A unifying view on dataset shift in
#   classification", Pattern Recognition.
# ==============================================================================

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as scipy_stats

log = logging.getLogger("MedVerify.DistributionRegistry")

# ---------------------------------------------------------------------------
# Gene distribution snapshot — stored at training time
# ---------------------------------------------------------------------------

@dataclass
class GeneDistributionSnapshot:
    """
    Per-gene statistical summary of the training cohort distribution.

    Stores sufficient statistics to reconstruct the distribution shape
    without storing raw sample data (HIPAA Safe Harbor compliant —
    no patient-level data, only aggregate statistics).

    Fields
    ------
    gene : str
        Hugo gene symbol.
    n : int
        Number of training samples used.
    mean : float
        Arithmetic mean of log2-transformed expression.
    std : float
        Standard deviation.
    median : float
        50th percentile.
    q25, q75 : float
        Inter-quartile range bounds.
    q05, q95 : float
        5th and 95th percentiles (tail behaviour).
    min_val, max_val : float
        Range.
    quantiles_100 : list of float
        100-point empirical CDF (1st–99th percentile + endpoints).
        Stored to enable KS and Wasserstein computation at validation time.
    platform : str
        Expression platform label (e.g. "RNA-seq_TPM", "microarray").
    normalization : str
        Normalization applied (e.g. "log2(x+1)").
    cohort_id : str
        Study identifier.
    """
    gene: str
    n: int
    mean: float
    std: float
    median: float
    q25: float
    q75: float
    q05: float
    q95: float
    min_val: float
    max_val: float
    quantiles_100: List[float]   # 101 points: [0th, 1st, ..., 100th percentile]
    platform: str = "RNA-seq"
    normalization: str = "log2(x+1)"
    cohort_id: str = "unknown"

    @classmethod
    def from_array(
        cls,
        gene: str,
        values: np.ndarray,
        cohort_id: str = "unknown",
        platform: str = "RNA-seq",
        normalization: str = "log2(x+1)",
    ) -> "GeneDistributionSnapshot":
        """
        Computes a snapshot from a 1-D array of expression values.

        Only aggregate statistics are computed — raw values are NOT stored
        (HIPAA Safe Harbor de-identification: no PHI retained).

        Parameters
        ----------
        gene : str
            Hugo gene symbol.
        values : np.ndarray
            Raw expression values (must already be normalized/transformed).
        cohort_id : str
            Study ID for provenance tracking.
        """
        v = values[~np.isnan(values)]
        if len(v) == 0:
            v = np.array([0.0])

        percentiles = np.percentile(v, np.linspace(0, 100, 101)).tolist()

        return cls(
            gene          = gene,
            n             = int(len(v)),
            mean          = float(np.mean(v)),
            std           = float(np.std(v)),
            median        = float(np.median(v)),
            q25           = float(np.percentile(v, 25)),
            q75           = float(np.percentile(v, 75)),
            q05           = float(np.percentile(v, 5)),
            q95           = float(np.percentile(v, 95)),
            min_val       = float(np.min(v)),
            max_val       = float(np.max(v)),
            quantiles_100 = [round(x, 6) for x in percentiles],
            platform      = platform,
            normalization = normalization,
            cohort_id     = cohort_id,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GeneDistributionSnapshot":
        return cls(**d)


# ---------------------------------------------------------------------------
# Cohort distribution manifest — full training snapshot
# ---------------------------------------------------------------------------

@dataclass
class CohortDistributionManifest:
    """
    Complete per-cohort distribution manifest persisted at training time.

    This is the object that the domain-shift detector uses at validation time.
    It contains one GeneDistributionSnapshot per gene in the training panel.

    Serializes to / from JSON for persistence alongside the leaderboard store.

    HIPAA Note
    ----------
    This object contains ONLY aggregate statistics. No patient-level data,
    identifiers, or PHI of any kind. Safe for storage and transmission in
    compliance with HIPAA Safe Harbor (45 CFR §164.514(b)).
    """
    cohort_id: str
    study_id: str
    gene_panel: List[str]
    n_patients: int
    platform: str
    normalization: str
    created_at: str
    schema_version: str = "1.0"
    gene_snapshots: Dict[str, dict] = field(default_factory=dict)

    def add_snapshot(self, snap: GeneDistributionSnapshot) -> None:
        self.gene_snapshots[snap.gene] = snap.to_dict()

    def get_snapshot(self, gene: str) -> Optional[GeneDistributionSnapshot]:
        d = self.gene_snapshots.get(gene)
        return GeneDistributionSnapshot.from_dict(d) if d else None

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent)

    @classmethod
    def from_json(cls, s: str) -> "CohortDistributionManifest":
        d = json.loads(s)
        return cls(**d)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.to_json())

    @classmethod
    def load(cls, path: str) -> "CohortDistributionManifest":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_json(fh.read())


# ---------------------------------------------------------------------------
# Registry builder — called at training time
# ---------------------------------------------------------------------------

class TrainingDistributionRegistry:
    """
    Builds and persists a CohortDistributionManifest from the training
    cohort DataFrame at the end of the main pipeline run.

    This is the CORRECT first step for domain-shift detection.
    The manifest is stored alongside the leaderboard JSON and loaded
    by DomainShiftDetector at validation time.

    HIPAA
    -----
    Only aggregate statistics are extracted from df_master.
    Raw patient data is never written to disk by this class.

    Usage
    -----
    At the end of run_pipeline():

        registry = TrainingDistributionRegistry(
            df_master     = df_master,
            gene_symbols  = gene_symbols,
            cohort_id     = config["study_id"],
            platform      = "RNA-seq",
        )
        manifest = registry.build()
        manifest.save("training_distribution_manifest.json")

    Then at external validation time:

        manifest = CohortDistributionManifest.load("training_distribution_manifest.json")
        detector = DomainShiftDetector(manifest)
        report   = detector.compare(df_external, gene_symbols)
    """

    def __init__(
        self,
        df_master: "pd.DataFrame",
        gene_symbols: List[str],
        cohort_id: str = "unknown",
        platform: str = "RNA-seq",
        normalization: str = "log2(x+1)",
    ):
        self.df           = df_master
        self.gene_symbols = gene_symbols
        self.cohort_id    = cohort_id
        self.platform     = platform
        self.normalization = normalization

    def build(self) -> CohortDistributionManifest:
        """
        Computes per-gene snapshots for all genes in the training panel.

        Only aggregate statistics are computed — no patient-level data retained.

        Returns
        -------
        CohortDistributionManifest
            Fully populated manifest ready for persistence.
        """
        from datetime import datetime

        manifest = CohortDistributionManifest(
            cohort_id    = self.cohort_id,
            study_id     = self.cohort_id,
            gene_panel   = list(self.gene_symbols),
            n_patients   = len(self.df),
            platform     = self.platform,
            normalization = self.normalization,
            created_at   = datetime.now().isoformat(),
        )

        for gene in self.gene_symbols:
            if gene not in self.df.columns:
                log.warning(f"[DistRegistry] Gene '{gene}' not in df — skipping.")
                continue
            values = self.df[gene].values.astype(float)
            snap   = GeneDistributionSnapshot.from_array(
                gene         = gene,
                values       = values,
                cohort_id    = self.cohort_id,
                platform     = self.platform,
                normalization = self.normalization,
            )
            manifest.add_snapshot(snap)
            log.info(
                f"[DistRegistry] {gene}: "
                f"mean={snap.mean:.3f}, std={snap.std:.3f}, n={snap.n}"
            )

        log.info(
            f"[DistRegistry] Built manifest for '{self.cohort_id}': "
            f"{len(manifest.gene_snapshots)} genes."
        )
        return manifest