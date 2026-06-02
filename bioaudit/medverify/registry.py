# ==============================================================================
# MedVerify AI — Benchmark Registry & Reliability Certification Layer
# Module: benchmarking/registry.py
#
# ARCHITECTURE
# ============
# This module transforms MedVerify from a collection of metrics into a
# benchmarking infrastructure. Three concerns are handled here:
#
#   1. BenchmarkRegistry      — tracks submitted models, cohorts, and runs
#   2. ReliabilityCertificate — generates signed, exportable certificates
#   3. BenchmarkSnapshot      — immutable point-in-time leaderboard snapshots
#
# DESIGN PRINCIPLES
# =================
# - All registry writes are atomic (write-to-tmp then rename)
# - Certificates are content-addressed: SHA-256 of the metric payload
#   is the certificate ID — tampering invalidates the ID
# - Snapshots are append-only: old snapshots are never modified
# - The registry is backend-agnostic: JSON now, SQLite/Redis later
#
# METRICS TRACKED (v1.0 — peer-reviewed only)
# ============================================
# Certificates track: CSTS, SCS (Arjovsky 2019), IS (Peters 2016),
# predictive_r2, c_index, brier_skill, calibration_slope.
# REMOVED: SD (Stability Deviation), SSI (Shortcut Sparing Index),
#          VR (Variance Ratio) — replaced by SCS and IS.
#
# HIPAA COMPLIANCE
# ================
# Certificates contain ONLY model metric scores and cohort identifiers.
# No patient-level data, PHI, or de-identified individual records.
# hipaa_compliant field documents the de-identification attestation.
# Compliant with HIPAA Safe Harbor (45 CFR §164.514(b)).
# ==============================================================================

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

log = logging.getLogger("MedVerify.BenchmarkRegistry")


# ---------------------------------------------------------------------------
# Certificate
# ---------------------------------------------------------------------------

@dataclass
class ReliabilityCertificate:
    """
    Signed reliability certificate for a single model evaluation.

    The certificate_id is a SHA-256 hash of the canonical metric payload,
    making it tamper-evident: any modification to the scores changes the ID.

    HIPAA Note
    ----------
    This certificate contains ONLY aggregate model metrics and cohort labels.
    No patient-level data is included. hipaa_compliant = True attests that
    the underlying data used for evaluation was de-identified per HIPAA
    Safe Harbor (45 CFR §164.514(b)).

    Fields
    ------
    certificate_id : str
        SHA-256 hex digest of canonical_payload. Primary identifier.
    model_name : str
        Submitted model identifier.
    accreditation_tier : str
        Tier awarded (PLATINUM TIER, GOLD TIER, SILVER TIER, BRONZE TIER,
        UNACCREDITED).
    deployment_class : str
        DEPLOY_PRO | DEPLOY | ADVISORY | BLOCKED
    issued_at : str
        ISO-8601 UTC timestamp.
    valid_until : str
        ISO-8601 UTC timestamp. Certificates expire after 365 days.
    platform_version : str
        MedVerify platform version used for evaluation.
    metrics : dict
        All EMV metric scores. v1.0: SCS, IS, R², CSTS, c-index.
        Does NOT contain SD, SSI, or VR (removed in v1.0).
    csts_breakdown : dict
        Full CSTS component breakdown (SHD, F1, ESAS, SCC, STPS).
    domain_shift_summary : dict
        Aggregate domain shift report summary.
    harmonization_applied : str
        Harmonization method applied ("none" if skipped).
    training_cohort_id : str
        Training cohort used.
    external_cohort_id : str
        External validation cohort used.
    is_bootstrap_approximated : bool
        True if the IS was computed via single-cohort bootstrap (approximation).
        False if multi-cohort KS-based IS was used. PLATINUM requires False.
    hipaa_compliant : bool
        True if the evaluation was performed on HIPAA Safe Harbor de-identified
        data and no PHI is contained in this certificate.
    canonical_payload : str
        JSON string of the metric payload used to compute certificate_id.
        Stored for auditability.
    schema_version : str
    """
    certificate_id: str
    model_name: str
    accreditation_tier: str
    deployment_class: str
    issued_at: str
    valid_until: str
    platform_version: str
    metrics: Dict[str, Any]
    csts_breakdown: Dict[str, Any]
    domain_shift_summary: Dict[str, Any]
    harmonization_applied: str
    training_cohort_id: str
    external_cohort_id: str
    canonical_payload: str
    is_bootstrap_approximated: bool = False
    hipaa_compliant: bool = True
    schema_version: str = "1.0"

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def verify(self) -> bool:
        """
        Re-computes the certificate_id from the live metric fields and checks
        it matches the stored certificate_id.

        Detects both:
        - In-memory tampering (mutating .metrics, .accreditation_tier, etc.)
        - On-disk tampering (loading a modified JSON file)

        Returns True if the certificate is unmodified.
        """
        live_payload = json.dumps(
            {
                "model_name":                self.model_name,
                "accreditation_tier":        self.accreditation_tier,
                "deployment_class":          self.deployment_class,
                "metrics":                   self.metrics,
                "training_cohort_id":        self.training_cohort_id,
                "external_cohort_id":        self.external_cohort_id,
                "platform_version":          self.platform_version,
                "is_bootstrap_approximated": self.is_bootstrap_approximated,
                "hipaa_compliant":           self.hipaa_compliant,
            },
            sort_keys=True, separators=(",", ":"),
        )
        expected = hashlib.sha256(live_payload.encode("utf-8")).hexdigest()
        return expected == self.certificate_id

    @classmethod
    def generate(
        cls,
        model_name: str,
        accreditation_tier: str,
        deployment_class: str,
        metrics: Dict[str, Any],
        csts_breakdown: Dict[str, Any],
        domain_shift_summary: Dict[str, Any],
        harmonization_applied: str,
        training_cohort_id: str,
        external_cohort_id: str,
        platform_version: str,
        validity_days: int = 365,
        is_bootstrap_approximated: bool = False,
        hipaa_compliant: bool = True,
    ) -> "ReliabilityCertificate":
        """
        Generates a new certificate with a content-addressed ID.

        The canonical_payload is a deterministic JSON encoding of the
        metrics dict. SHA-256 of this payload is the certificate_id.

        Parameters
        ----------
        hipaa_compliant : bool
            Set to True only when data was de-identified per HIPAA Safe Harbor.
            Certificates with hipaa_compliant=False carry an advisory warning
            and cannot be used for clinical deployment submissions.
        is_bootstrap_approximated : bool
            True when the IS in metrics was derived via single-cohort bootstrap.
            This is noted in the certificate — PLATINUM tier requires False.
        """
        from datetime import timedelta

        now        = datetime.now(timezone.utc)
        valid_until = now + timedelta(days=validity_days)

        canonical_payload = json.dumps(
            {
                "model_name":                model_name,
                "accreditation_tier":        accreditation_tier,
                "deployment_class":          deployment_class,
                "metrics":                   metrics,
                "training_cohort_id":        training_cohort_id,
                "external_cohort_id":        external_cohort_id,
                "platform_version":          platform_version,
                "is_bootstrap_approximated": is_bootstrap_approximated,
                "hipaa_compliant":           hipaa_compliant,
            },
            sort_keys=True, separators=(",", ":"),
        )
        certificate_id = hashlib.sha256(
            canonical_payload.encode("utf-8")
        ).hexdigest()

        if not hipaa_compliant:
            log.warning(
                f"[Registry] Certificate for '{model_name}' generated with "
                f"hipaa_compliant=False. This certificate cannot be used for "
                f"clinical deployment submissions."
            )

        return cls(
            certificate_id           = certificate_id,
            model_name               = model_name,
            accreditation_tier       = accreditation_tier,
            deployment_class         = deployment_class,
            issued_at                = now.isoformat(),
            valid_until              = valid_until.isoformat(),
            platform_version         = platform_version,
            metrics                  = metrics,
            csts_breakdown           = csts_breakdown,
            domain_shift_summary     = domain_shift_summary,
            harmonization_applied    = harmonization_applied,
            training_cohort_id       = training_cohort_id,
            external_cohort_id       = external_cohort_id,
            canonical_payload        = canonical_payload,
            is_bootstrap_approximated = is_bootstrap_approximated,
            hipaa_compliant          = hipaa_compliant,
        )


# ---------------------------------------------------------------------------
# Benchmark snapshot
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkSnapshot:
    """
    Immutable point-in-time snapshot of the leaderboard.

    Snapshots are append-only — once written they are never modified.
    The snapshot_id is a SHA-256 of the sorted certificate_ids, making
    the snapshot content-addressed.

    Fields
    ------
    snapshot_id : str
        SHA-256 of sorted certificate_ids.
    created_at : str
        ISO-8601 UTC timestamp.
    n_models : int
        Number of models in this snapshot.
    platform_version : str
        MedVerify version at snapshot time.
    certificate_ids : list of str
        Sorted list of all certificate IDs in this snapshot.
    notes : str
        Free-text annotation (e.g. "Pre-publication freeze").
    schema_version : str
    """
    snapshot_id: str
    created_at: str
    n_models: int
    platform_version: str
    certificate_ids: List[str]
    notes: str = ""
    schema_version: str = "1.0"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_certificates(
        cls,
        certificates: List[ReliabilityCertificate],
        platform_version: str,
        notes: str = "",
    ) -> "BenchmarkSnapshot":
        cert_ids = sorted(c.certificate_id for c in certificates)
        payload  = json.dumps(cert_ids, sort_keys=True, separators=(",", ":"))
        snap_id  = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return cls(
            snapshot_id      = snap_id,
            created_at       = datetime.now(timezone.utc).isoformat(),
            n_models         = len(certificates),
            platform_version = platform_version,
            certificate_ids  = cert_ids,
            notes            = notes,
        )


# ---------------------------------------------------------------------------
# Dataset Intelligence Registry entry
# ---------------------------------------------------------------------------

@dataclass
class DatasetIntelligenceResult:
    """
    Stored result of a Mode 2: Dataset Intelligence analysis.

    Mode 2 analyses dataset(s) without training any model and returns
    predicted performance metrics, SCS, IS, and a cohort sufficiency verdict.

    HIPAA: contains only aggregate statistics — no patient-level data.

    Fields
    ------
    analysis_id : str
        SHA-256 of (cohort_ids + gene_panel + timestamp).
    cohort_ids : list of str
        Cohort(s) analysed.
    gene_panel : list of str
        Gene panel used.
    predicted_generalizable_r2 : float
        Predicted R² ceiling for unseen data (causal graph topology + bootstrap).
    spurious_correlation_score : float or None
        SCS — fraction of prediction energy on causally stable features.
    invariance_score : float or None
        IS — multi-cohort or bootstrap approximation.
    is_bootstrap_approximated : bool
        True when single-cohort bootstrap IS was used.
    cohort_sufficiency_verdict : str
        "SUFFICIENT" | "MARGINAL" | "INSUFFICIENT" | "MULTI_COHORT_RECOMMENDED"
    recommended_action : str
        Concrete next step.
    comparison_table : list of dict
        Per-cohort metrics table (populated when ≥2 cohorts selected).
    created_at : str
        ISO-8601 UTC timestamp.
    schema_version : str
    """
    analysis_id: str
    cohort_ids: List[str]
    gene_panel: List[str]
    predicted_generalizable_r2: float
    spurious_correlation_score: Optional[float]
    invariance_score: Optional[float]
    is_bootstrap_approximated: bool
    cohort_sufficiency_verdict: str
    recommended_action: str
    comparison_table: List[Dict[str, Any]]
    created_at: str
    schema_version: str = "1.0"

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class BenchmarkRegistry:
    """
    Thread-safe, append-only benchmark registry with atomic file writes.

    Stores ReliabilityCertificates, BenchmarkSnapshots, and
    DatasetIntelligenceResults. All writes are atomic (write-tmp then rename).

    HIPAA
    -----
    This registry stores only model metrics and cohort labels.
    No patient-level data is ever written to disk.

    Directory layout
    ----------------
    registry_dir/
      certificates/
        {certificate_id}.json
      snapshots/
        {snapshot_id}.json
      dataset_intelligence/
        {analysis_id}.json
      index.json

    Parameters
    ----------
    registry_dir : str
        Root directory for registry storage.
    platform_version : str
        Current platform version string.
    """

    _LOCK = threading.Lock()

    def __init__(
        self,
        registry_dir: str,
        platform_version: str = "1.0",
    ):
        self.registry_dir     = os.path.abspath(registry_dir)
        self.platform_version = platform_version
        self._certs_dir       = os.path.join(self.registry_dir, "certificates")
        self._snaps_dir       = os.path.join(self.registry_dir, "snapshots")
        self._di_dir          = os.path.join(self.registry_dir, "dataset_intelligence")
        self._index_path      = os.path.join(self.registry_dir, "index.json")

        os.makedirs(self._certs_dir, exist_ok=True)
        os.makedirs(self._snaps_dir, exist_ok=True)
        os.makedirs(self._di_dir,    exist_ok=True)

        if not os.path.exists(self._index_path):
            self._write_json(self._index_path, {
                "certificates":         [],
                "snapshots":            [],
                "dataset_intelligence": [],
            })

    # ------------------------------------------------------------------
    # Certificates
    # ------------------------------------------------------------------

    def register_certificate(
        self,
        certificate: ReliabilityCertificate,
    ) -> str:
        """
        Stores a certificate and updates the index.

        Returns
        -------
        str
            The certificate_id.
        """
        with self._LOCK:
            cert_path = os.path.join(
                self._certs_dir, f"{certificate.certificate_id}.json"
            )
            self._write_json(cert_path, certificate.to_dict())

            index = self._read_json(self._index_path)
            cert_ids = [c["certificate_id"] for c in index["certificates"]]
            if certificate.certificate_id not in cert_ids:
                index["certificates"].append({
                    "certificate_id":          certificate.certificate_id,
                    "model_name":              certificate.model_name,
                    "tier":                    certificate.accreditation_tier,
                    "deployment_class":        certificate.deployment_class,
                    "issued_at":               certificate.issued_at,
                    "is_bootstrap_is":         certificate.is_bootstrap_approximated,
                    "hipaa_compliant":         certificate.hipaa_compliant,
                })
                self._write_json(self._index_path, index)

        log.info(
            f"[Registry] Certificate registered: "
            f"{certificate.certificate_id[:12]}... "
            f"({certificate.model_name} → {certificate.accreditation_tier}, "
            f"HIPAA={certificate.hipaa_compliant})"
        )
        return certificate.certificate_id

    def get_certificate(self, certificate_id: str) -> Optional[ReliabilityCertificate]:
        """Loads a certificate by ID. Returns None if not found."""
        cert_path = os.path.join(self._certs_dir, f"{certificate_id}.json")
        if not os.path.exists(cert_path):
            return None
        d = self._read_json(cert_path)
        # Forward-compat: fill missing fields introduced in v1.0
        d.setdefault("is_bootstrap_approximated", False)
        d.setdefault("hipaa_compliant", True)
        return ReliabilityCertificate(**d)

    def list_certificates(self) -> List[dict]:
        """Returns the lightweight index entries for all registered certificates."""
        index = self._read_json(self._index_path)
        return index.get("certificates", [])

    def load_all_certificates(self) -> List[ReliabilityCertificate]:
        """Loads and returns all full certificate objects."""
        certs = []
        for entry in self.list_certificates():
            cert = self.get_certificate(entry["certificate_id"])
            if cert:
                certs.append(cert)
        return certs

    # ------------------------------------------------------------------
    # Snapshots
    # ------------------------------------------------------------------

    def take_snapshot(self, notes: str = "") -> BenchmarkSnapshot:
        """
        Creates an immutable snapshot of the current leaderboard state.

        Used for:
        - Pre-publication freezes
        - Regulatory audit submissions
        - Reproducible benchmark comparisons over time
        """
        with self._LOCK:
            certs    = self.load_all_certificates()
            snapshot = BenchmarkSnapshot.from_certificates(
                certificates     = certs,
                platform_version = self.platform_version,
                notes            = notes,
            )
            snap_path = os.path.join(
                self._snaps_dir, f"{snapshot.snapshot_id}.json"
            )
            self._write_json(snap_path, snapshot.to_dict())

            index = self._read_json(self._index_path)
            index.setdefault("snapshots", []).append({
                "snapshot_id": snapshot.snapshot_id,
                "created_at":  snapshot.created_at,
                "n_models":    snapshot.n_models,
                "notes":       notes,
            })
            self._write_json(self._index_path, index)

        log.info(
            f"[Registry] Snapshot created: {snapshot.snapshot_id[:12]}... "
            f"({snapshot.n_models} models)"
        )
        return snapshot

    def get_snapshot(self, snapshot_id: str) -> Optional[BenchmarkSnapshot]:
        """Loads a snapshot by ID. Returns None if not found."""
        snap_path = os.path.join(self._snaps_dir, f"{snapshot_id}.json")
        if not os.path.exists(snap_path):
            return None
        d = self._read_json(snap_path)
        return BenchmarkSnapshot(**d)

    def list_snapshots(self) -> List[dict]:
        """Returns lightweight index entries for all snapshots."""
        index = self._read_json(self._index_path)
        return index.get("snapshots", [])

    # ------------------------------------------------------------------
    # Dataset Intelligence (Mode 2) results
    # ------------------------------------------------------------------

    def register_dataset_intelligence(
        self,
        result: DatasetIntelligenceResult,
    ) -> str:
        """
        Stores a Mode 2 Dataset Intelligence analysis result.

        Returns
        -------
        str
            The analysis_id.
        """
        with self._LOCK:
            path = os.path.join(self._di_dir, f"{result.analysis_id}.json")
            self._write_json(path, result.to_dict())

            index = self._read_json(self._index_path)
            di_ids = [e["analysis_id"] for e in index.get("dataset_intelligence", [])]
            if result.analysis_id not in di_ids:
                index.setdefault("dataset_intelligence", []).append({
                    "analysis_id":      result.analysis_id,
                    "cohort_ids":       result.cohort_ids,
                    "created_at":       result.created_at,
                    "verdict":          result.cohort_sufficiency_verdict,
                    "predicted_r2":     result.predicted_generalizable_r2,
                })
                self._write_json(self._index_path, index)

        log.info(
            f"[Registry] Dataset Intelligence result registered: "
            f"{result.analysis_id[:12]}... "
            f"(cohorts={result.cohort_ids}, verdict={result.cohort_sufficiency_verdict})"
        )
        return result.analysis_id

    def get_dataset_intelligence(self, analysis_id: str) -> Optional[DatasetIntelligenceResult]:
        """Loads a Mode 2 result by analysis_id. Returns None if not found."""
        path = os.path.join(self._di_dir, f"{analysis_id}.json")
        if not os.path.exists(path):
            return None
        d = self._read_json(path)
        return DatasetIntelligenceResult(**d)

    def list_dataset_intelligence(self) -> List[dict]:
        """Returns lightweight index entries for all Mode 2 results."""
        index = self._read_json(self._index_path)
        return index.get("dataset_intelligence", [])

    # ------------------------------------------------------------------
    # Certificate verification
    # ------------------------------------------------------------------

    def verify_certificate(self, certificate_id: str) -> Dict[str, Any]:
        """
        Verifies a certificate's integrity by re-computing its hash.

        Returns a verification report dict with 'valid' bool and detail.
        """
        cert = self.get_certificate(certificate_id)
        if cert is None:
            return {"valid": False, "reason": "Certificate not found in registry."}

        is_valid = cert.verify()
        from datetime import datetime as dt
        try:
            expiry  = dt.fromisoformat(cert.valid_until.replace("Z", "+00:00"))
            expired = dt.now(timezone.utc) > expiry
        except Exception:
            expired = False

        return {
            "valid":                     is_valid and not expired,
            "hash_valid":                is_valid,
            "expired":                   expired,
            "certificate_id":            certificate_id,
            "model_name":                cert.model_name,
            "issued_at":                 cert.issued_at,
            "valid_until":               cert.valid_until,
            "tier":                      cert.accreditation_tier,
            "hipaa_compliant":           cert.hipaa_compliant,
            "is_bootstrap_approximated": cert.is_bootstrap_approximated,
            "reason": (
                "OK" if (is_valid and not expired)
                else ("Hash mismatch — certificate tampered." if not is_valid
                      else "Certificate expired — re-evaluation required.")
            ),
        }

    # ------------------------------------------------------------------
    # Internal I/O helpers
    # ------------------------------------------------------------------

    def _write_json(self, path: str, data: dict) -> None:
        """Atomic write: write to .tmp then os.replace."""
        tmp = path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, default=str)
            os.replace(tmp, path)
        except OSError as e:
            log.error(f"[Registry] Write failed for {path}: {e}")
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _read_json(self, path: str) -> dict:
        """Reads JSON file, returning empty dict on error."""
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (json.JSONDecodeError, OSError) as e:
            log.error(f"[Registry] Read failed for {path}: {e}")
            return {}