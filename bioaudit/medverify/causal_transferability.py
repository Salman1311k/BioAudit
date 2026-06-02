# ==============================================================================
# MedVerify AI — Causal Structure Transferability Suite (CSTS)
# Module: metrics/causal_transferability.py
#
# REPLACES: ExternalReproducibilityScore (ERS) — binary edge sign concordance
#
# SCIENTIFIC RATIONALE FOR REPLACEMENT
# =====================================
# The original ERS computed sign(A_train[i,j]) == sign(A_ext[i,j]) per edge
# and averaged. This has four critical flaws:
#
#   1. BINARY — loses all magnitude information. An edge with coefficient 0.01
#      and one with 0.95 are treated identically.
#   2. FALSE POSITIVES INVISIBLE — edges present in external but absent in
#      training (spurious new edges) are never penalized.
#   3. FALSE NEGATIVES INVISIBLE — edges present in training but absent in
#      external (lost edges) are only partially captured.
#   4. TOPOLOGY CHANGES IGNORED — a graph with identical edge signs but
#      completely different connectivity scores ERS=1.0.
#
# The Causal Structure Transferability Suite (CSTS) replaces ERS with five
# complementary metrics that together give a complete picture:
#
# METRIC A: Structural Hamming Distance (SHD)
#   SHD counts the minimum number of edge insertions, deletions, and
#   reversals required to transform one DAG into another.
#   SHD = FP + FN + FR (false positives + false negatives + reversals)
#   Normalized: SHD_norm = SHD / p(p-1) where p = n_genes
#   Range [0, 1]. 0 = identical structure.
#   REFERENCE: Tsamardinos et al. (2006), Machine Learning 65(1):31-78
#
# METRIC B: Edge Precision / Recall / F1
#   Treats the training adjacency matrix as "ground truth" and the external
#   matrix as "predictions". Computes standard IR metrics on the binary
#   edge sets (thresholded at the engine's coefficient threshold).
#   Precision = TP / (TP + FP): fraction of external edges that are genuine
#   Recall    = TP / (TP + FN): fraction of training edges recovered
#   F1        = harmonic mean of precision and recall
#
# METRIC C: Effect-Size Agreement Score (ESAS)
#   For edges present in BOTH graphs (shared active edges), computes the
#   mean absolute proportional difference in coefficient magnitudes:
#   ESAS = 1 - mean(|coef_train - coef_ext| / (|coef_train| + ε))
#   Range [0, 1]. 1 = identical magnitudes on shared edges.
#
# METRIC D: Spearman Coefficient Correlation (SCC)
#   Spearman rank correlation of the flattened adjacency matrices
#   (all p×p entries, including zeros). Rank-based, robust to outliers.
#   Range [-1, 1]. > 0.70 is a strong transferability signal.
#   Using Spearman rather than Pearson because the distribution of
#   coefficients is heavily zero-inflated and right-skewed.
#
# METRIC E: Signed Topology Preservation Score (STPS)
#   Extends ERS (sign concordance) by weighting each edge by its
#   magnitude in the training graph:
#   STPS = Σ_ij [w_ij × I(sign_ij_match)] / Σ_ij w_ij
#   where w_ij = |A_train[i,j]| and I(sign_ij_match) ∈ {0,1}
#   This gives larger edges more weight — small noisy edges don't dominate.
#
# COMPOSITE CSTS SCORE
# ====================
# CSTS = 0.30 × (1 - SHD_norm)   [structure]
#       + 0.25 × F1               [edge set quality]
#       + 0.20 × ESAS             [magnitude agreement]
#       + 0.15 × max(SCC, 0)      [rank correlation]
#       + 0.10 × STPS             [sign preservation]
#
# Weights reflect decreasing informativeness: topology > edge quality >
# magnitude > rank > sign. All components are in [0,1].
#
# INTERPRETATION
# ==============
# CSTS ≥ 0.80: Strong transferability — causal structure transfers well
# CSTS ≥ 0.60: Moderate transferability — most signal preserved
# CSTS ≥ 0.40: Weak transferability — significant structural changes
# CSTS < 0.40: Poor transferability — causal structure does not generalize
#
# REPLACES ERS IN: compute_accreditation_tier_v2(), external validation report
# BACKWARD COMPAT: CSTS score is exposed as "external_reproducibility_score"
#   in the EMV scores dict so existing leaderboard entries remain valid.
#   A "csts_breakdown" sub-dict provides the full component breakdown.
# ==============================================================================

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy import stats as scipy_stats

log = logging.getLogger("MedVerify.CSTS")


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class CSTSResult:
    """
    Full output of the Causal Structure Transferability Suite.

    All component scores are in [0, 1] except spearman_cc which is in [-1, 1].

    Fields
    ------
    csts_score : float
        Composite transferability score [0, 1]. This replaces ERS.
    shd : int
        Raw Structural Hamming Distance (edge insertions + deletions + reversals).
    shd_normalized : float
        SHD / p(p-1). [0, 1]. Lower is better.
    precision : float
        Edge precision (external vs training edge set).
    recall : float
        Edge recall (fraction of training edges recovered in external).
    f1 : float
        Harmonic mean of precision and recall.
    esas : float
        Effect-Size Agreement Score on shared active edges.
    spearman_cc : float
        Spearman rank correlation of full flattened adjacency matrices.
    spearman_pvalue : float
        p-value of Spearman correlation.
    stps : float
        Signed Topology Preservation Score (magnitude-weighted sign concordance).
    n_training_edges : int
        Number of active edges in training graph (above threshold).
    n_external_edges : int
        Number of active edges in external graph.
    n_shared_edges : int
        Number of edges active in both (true positives).
    n_false_positives : int
        Edges in external but not training.
    n_false_negatives : int
        Edges in training but not external.
    n_reversals : int
        Edges present in both but with flipped direction (if applicable).
    transferability_class : str
        "STRONG" | "MODERATE" | "WEAK" | "POOR"
    threshold_used : float
        Coefficient threshold used to binarize adjacency matrices.
    """
    csts_score: float
    shd: int
    shd_normalized: float
    precision: float
    recall: float
    f1: float
    esas: float
    spearman_cc: float
    spearman_pvalue: float
    stps: float
    n_training_edges: int
    n_external_edges: int
    n_shared_edges: int
    n_false_positives: int
    n_false_negatives: int
    n_reversals: int
    transferability_class: str
    threshold_used: float

    def to_dict(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)

    @property
    def external_reproducibility_score(self) -> float:
        """
        Backward-compatible alias for CSTS score.
        Allows existing code using 'external_reproducibility_score' to keep
        working after the ERS → CSTS migration.
        """
        return self.csts_score


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

class CausalStructureTransferability:
    """
    Computes the Causal Structure Transferability Suite (CSTS) between
    a training adjacency matrix and an external validation adjacency matrix.

    Parameters
    ----------
    threshold : float
        Coefficient magnitude threshold for binarizing adjacency matrices.
        Edges with |coef| < threshold are treated as absent.
        Should match the threshold used by UnifiedCausalEngine.

    Usage
    -----
        csts = CausalStructureTransferability(threshold=0.05)
        result = csts.compute(A_train, A_external)
        print(result.csts_score)
        print(result.shd)
        print(result.to_dict())
    """

    # Composite CSTS weights — must sum to 1.0
    W_SHD  = 0.30
    W_F1   = 0.25
    W_ESAS = 0.20
    W_SCC  = 0.15
    W_STPS = 0.10

    def __init__(self, threshold: float = 0.05):
        self.threshold = threshold

    def compute(
        self,
        A_train: np.ndarray,
        A_external: np.ndarray,
    ) -> CSTSResult:
        """
        Computes all CSTS components and the composite score.

        Parameters
        ----------
        A_train : np.ndarray, shape (p, p)
            Adjacency matrix from the training cohort (DirectLiNGAM output).
            A_train[i, j] ≠ 0 means gene i → gene j with that coefficient.
        A_external : np.ndarray, shape (p, p)
            Adjacency matrix from the external cohort.

        Returns
        -------
        CSTSResult
            All metric components and composite CSTS score.

        Raises
        ------
        ValueError
            If matrices have different shapes or are not square.
        """
        A_train    = np.array(A_train,    dtype=float)
        A_external = np.array(A_external, dtype=float)

        if A_train.shape != A_external.shape:
            raise ValueError(
                f"Adjacency matrix shape mismatch: "
                f"training={A_train.shape} vs external={A_external.shape}"
            )
        if A_train.ndim != 2 or A_train.shape[0] != A_train.shape[1]:
            raise ValueError("Adjacency matrices must be square 2-D arrays.")

        p = A_train.shape[0]
        max_edges = p * (p - 1)   # directed graph, no self-loops

        # Binary edge masks
        B_train = (np.abs(A_train)    >= self.threshold).astype(int)
        B_ext   = (np.abs(A_external) >= self.threshold).astype(int)
        # Zero out diagonal (no self-loops)
        np.fill_diagonal(B_train, 0)
        np.fill_diagonal(B_ext,   0)

        # ── METRIC A: Structural Hamming Distance ──────────────────────────
        shd, fp, fn, reversals = self._compute_shd(B_train, B_ext)
        shd_norm = round(shd / max(max_edges, 1), 4)

        # ── METRIC B: Edge Precision / Recall / F1 ────────────────────────
        tp        = int(np.logical_and(B_train, B_ext).sum())
        precision = tp / max(int(B_ext.sum()),   1)
        recall    = tp / max(int(B_train.sum()), 1)
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )

        # ── METRIC C: Effect-Size Agreement Score ─────────────────────────
        esas = self._compute_esas(A_train, A_external, B_train, B_ext)

        # ── METRIC D: Spearman Coefficient Correlation ────────────────────
        flat_train = A_train.ravel()
        flat_ext   = A_external.ravel()
        if flat_train.std() > 1e-9 and flat_ext.std() > 1e-9:
            scc_result    = scipy_stats.spearmanr(flat_train, flat_ext)
            spearman_cc   = float(scc_result.statistic)
            spearman_pval = float(scc_result.pvalue)
        else:
            spearman_cc   = 0.0
            spearman_pval = 1.0

        # ── METRIC E: Signed Topology Preservation Score ──────────────────
        stps = self._compute_stps(A_train, A_external, B_train)

        # ── COMPOSITE CSTS SCORE ──────────────────────────────────────────
        # SHD component: (1 - SHD_norm) so higher is better
        # SCC: clamp to [0,1] — negative correlation is as bad as 0
        csts = (
            self.W_SHD  * (1.0 - shd_norm)
          + self.W_F1   * f1
          + self.W_ESAS * esas
          + self.W_SCC  * max(0.0, spearman_cc)
          + self.W_STPS * stps
        )
        csts = round(float(np.clip(csts, 0.0, 1.0)), 4)

        # ── TRANSFERABILITY CLASSIFICATION ────────────────────────────────
        if csts >= 0.80:
            t_class = "STRONG"
        elif csts >= 0.60:
            t_class = "MODERATE"
        elif csts >= 0.40:
            t_class = "WEAK"
        else:
            t_class = "POOR"

        result = CSTSResult(
            csts_score           = csts,
            shd                  = shd,
            shd_normalized       = shd_norm,
            precision            = round(precision, 4),
            recall               = round(recall, 4),
            f1                   = round(f1, 4),
            esas                 = round(esas, 4),
            spearman_cc          = round(spearman_cc, 4),
            spearman_pvalue      = round(spearman_pval, 6),
            stps                 = round(stps, 4),
            n_training_edges     = int(B_train.sum()),
            n_external_edges     = int(B_ext.sum()),
            n_shared_edges       = tp,
            n_false_positives    = fp,
            n_false_negatives    = fn,
            n_reversals          = reversals,
            transferability_class = t_class,
            threshold_used       = self.threshold,
        )

        log.info(
            f"[CSTS] score={csts:.4f} ({t_class}) | "
            f"SHD={shd}(norm={shd_norm:.3f}) | "
            f"F1={f1:.3f} | ESAS={esas:.3f} | "
            f"SCC={spearman_cc:.3f} | STPS={stps:.3f}"
        )
        return result

    # ------------------------------------------------------------------
    # Component implementations
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_shd(
        B_train: np.ndarray,
        B_ext: np.ndarray,
    ) -> Tuple[int, int, int, int]:
        """
        Computes Structural Hamming Distance components.

        SHD = FP + FN + reversals

        A reversal is an edge (i→j) in training that appears as (j→i)
        in external. We count it as one reversal (not FP + FN = 2)
        because it represents a single structural error.

        Returns
        -------
        (shd, fp, fn, reversals) : tuple of int
        """
        p = B_train.shape[0]
        reversals = 0
        fp_pairs  = set()
        fn_pairs  = set()

        for i in range(p):
            for j in range(i + 1, p):
                train_ij = B_train[i, j]
                train_ji = B_train[j, i]
                ext_ij   = B_ext[i, j]
                ext_ji   = B_ext[j, i]

                # Reversal: training has i→j, external has j→i (or vice versa)
                if train_ij == 1 and train_ji == 0 and ext_ij == 0 and ext_ji == 1:
                    reversals += 1
                elif train_ij == 0 and train_ji == 1 and ext_ij == 1 and ext_ji == 0:
                    reversals += 1
                else:
                    # FP: edge in external not in training
                    if ext_ij == 1 and train_ij == 0:
                        fp_pairs.add((i, j))
                    if ext_ji == 1 and train_ji == 0:
                        fp_pairs.add((j, i))
                    # FN: edge in training not in external
                    if train_ij == 1 and ext_ij == 0:
                        fn_pairs.add((i, j))
                    if train_ji == 1 and ext_ji == 0:
                        fn_pairs.add((j, i))

        fp  = len(fp_pairs)
        fn  = len(fn_pairs)
        shd = fp + fn + reversals
        return shd, fp, fn, reversals

    @staticmethod
    def _compute_esas(
        A_train: np.ndarray,
        A_ext: np.ndarray,
        B_train: np.ndarray,
        B_ext: np.ndarray,
    ) -> float:
        """
        Effect-Size Agreement Score on shared active edges.

        For each edge active in BOTH training and external, computes the
        absolute proportional deviation of external coefficient from training:

            deviation_ij = |coef_train - coef_ext| / (|coef_train| + ε)

        ESAS = 1 - mean(deviation) over shared edges, clamped to [0, 1].

        Returns 0.5 (neutral) when no shared edges exist — we cannot claim
        agreement or disagreement on an empty shared edge set.
        """
        shared_mask = np.logical_and(B_train.astype(bool), B_ext.astype(bool))
        # Remove diagonal
        np.fill_diagonal(shared_mask, False)

        if not shared_mask.any():
            log.warning(
                "[CSTS] No shared active edges found for ESAS computation — "
                "returning 0.5 (neutral). This may indicate near-zero overlap "
                "in causal structure between cohorts."
            )
            return 0.5

        coef_train = A_train[shared_mask]
        coef_ext   = A_ext[shared_mask]
        epsilon    = 1e-9

        deviations = np.abs(coef_train - coef_ext) / (np.abs(coef_train) + epsilon)
        # Proportional deviation can exceed 1 (sign flip counted as FP/FN in SHD,
        # but coefficient magnitude deviation can still be large). Cap at 1.
        deviations = np.clip(deviations, 0.0, 1.0)
        esas = float(1.0 - np.mean(deviations))
        return float(np.clip(esas, 0.0, 1.0))

    @staticmethod
    def _compute_stps(
        A_train: np.ndarray,
        A_ext: np.ndarray,
        B_train: np.ndarray,
    ) -> float:
        """
        Signed Topology Preservation Score — magnitude-weighted ERS.

        For all edges active in the TRAINING graph:
            weight    = |A_train[i,j]|
            sign_match = int(sign(A_train[i,j]) == sign(A_ext[i,j]))
            STPS = Σ (weight × sign_match) / Σ weight

        Larger training edges are given more weight. This prevents
        many small noisy edges from dominating the score.

        Returns 0.5 if training graph has no active edges.
        """
        active_mask = B_train.astype(bool)
        np.fill_diagonal(active_mask, False)

        if not active_mask.any():
            return 0.5

        weights     = np.abs(A_train[active_mask])
        total_w     = weights.sum()

        if total_w < 1e-12:
            return 0.5

        # sign agreement: both positive, both negative, or both zero
        sign_train  = np.sign(A_train[active_mask])
        sign_ext    = np.sign(A_ext[active_mask])
        sign_match  = (sign_train == sign_ext).astype(float)

        stps = float(np.sum(weights * sign_match) / total_w)
        return float(np.clip(stps, 0.0, 1.0))
