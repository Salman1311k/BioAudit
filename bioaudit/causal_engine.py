# ==============================================================================
# MedVerify AI v0.9 — causal_engine.py  (COMPATIBILITY SHIM)
# ==============================================================================
#
# ARCHITECTURE NOTE (v0.9 split):
# --------------------------------
# The original 4,986-line causal_engine.py has been split into two focused
# modules to address the single-file maintainability issue:
#
#    causal_engine_core.py       (~2,728 lines)
#    causal_engine_validation.py (~2,349 lines)
#
# This shim re-exports the full public API from both modules so that ALL
# existing import statements continue to work without modification.
#
# FILE LAYOUT (medverify-platform/):
# ------------------------------------
#   causal_engine.py              ← this shim
#   causal_engine_core.py
#   causal_engine_validation.py
#   app.py
#   medverify/                    ← ALL v1.0 modules live here, FLAT (no sub-folders)
#     __init__.py                 ← marks medverify/ as a package (created if absent)
#     distribution_registry.py
#     domain_shift.py
#     harmonizer.py
#     causal_transferability.py
#     clinical_generalizability.py
#     external_validation_engine_v2.py
#     registry.py
#     benchmark_config.py
#
# IMPORT STRATEGY:
# ----------------
# We add medverify/ to sys.path so all files inside it are importable directly
# by filename (e.g. `from distribution_registry import ...`).
# We do NOT use sub-package prefixes like `metrics.causal_transferability`
# because those sub-folders do not exist.
# ==============================================================================

import sys as _sys
import os as _os

# ── 0. Add medverify/ to path so its flat files are importable by name ────────
_medverify_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "medverify")
if _medverify_path not in _sys.path:
    _sys.path.insert(0, _medverify_path)

# Ensure medverify/__init__.py exists so Python treats it as a package,
# which prevents the circular-import / double-registration bug that occurs
# when the same .py file is found under two different module identities.
_init_path = _os.path.join(_medverify_path, "__init__.py")
if not _os.path.exists(_init_path):
    try:
        with open(_init_path, "w") as _f:
            _f.write("# MedVerify v1.0 scientific modules package\n")
    except OSError:
        pass  # read-only filesystem — proceed anyway

# ── 1. Core Module ────────────────────────────────────────────────────────────
from causal_engine_core import (
    NumpyEncoder,
    ACCREDITATION_TIERS,
    LEADERBOARD_ARCHETYPES,
    TIER_SORT_ORDER,
    COHORT_CONFIGS,
    EXTERNAL_COHORT_CONFIGS,
    PALETTE_ENGINE,
    compute_accreditation_tier,
    _estimate_failure_risk,
    UnifiedCausalEngine,
    AttritionAuditor,
    PreprocessingEngine,
    CBioPortalIngestionEngine,
    DynamicTranscriptomicPalette,
    ReportingEngine,
    run_pipeline,
    NullDistributionCalibrator,
    MultiCohortSweepOrchestrator,
)

# ── 2. Validation Module ──────────────────────────────────────────────────────
from causal_engine_validation import (
    MEDVERIFY_PLATFORM_VERSION,
    METRIC_FORMAL_DEFINITIONS,
    compute_accreditation_tier_v2,
    ExternalValidationEngine,
    SyntheticShortcutInjector,
    PermutationTestingEngine,
    ReliabilityUnderStressSuite,
    generate_benchmark_hash,
    generate_reproducibility_manifest,
    generate_audit_snapshot,
    ArchetypeCalibrationReport,
    ClinicalDeploymentChecklist,
    require_deployment_clearance,
)

# ── 3. Explicit __all__ ───────────────────────────────────────────────────────
__all__ = [
    "NumpyEncoder",
    "ACCREDITATION_TIERS", "LEADERBOARD_ARCHETYPES", "TIER_SORT_ORDER",
    "COHORT_CONFIGS", "EXTERNAL_COHORT_CONFIGS", "METRIC_FORMAL_DEFINITIONS",
    "PALETTE_ENGINE", "MEDVERIFY_PLATFORM_VERSION",
    "compute_accreditation_tier", "compute_accreditation_tier_v2",
    "_estimate_failure_risk",
    "UnifiedCausalEngine", "AttritionAuditor", "PreprocessingEngine",
    "CBioPortalIngestionEngine", "DynamicTranscriptomicPalette",
    "ReportingEngine", "run_pipeline",
    "ExternalValidationEngine", "SyntheticShortcutInjector",
    "PermutationTestingEngine", "ReliabilityUnderStressSuite",
    "NullDistributionCalibrator", "MultiCohortSweepOrchestrator",
    "generate_benchmark_hash", "generate_reproducibility_manifest",
    "generate_audit_snapshot",
    "ArchetypeCalibrationReport",
    "ClinicalDeploymentChecklist", "require_deployment_clearance",
]

# ── 4. v1.0 Scientific Modules (all flat inside medverify/) ──────────────────
import logging as _logging
_log = _logging.getLogger("MedVerify")

# ── 4a. Core flat files: distribution_registry, domain_shift, harmonizer ─────
# These three are imported FIRST and individually so a failure in one does
# not block the others, and error messages are precise.
try:
    from distribution_registry import (
        TrainingDistributionRegistry,
        CohortDistributionManifest,
        GeneDistributionSnapshot,
    )
    __all__ += [
        "TrainingDistributionRegistry", "CohortDistributionManifest",
        "GeneDistributionSnapshot",
    ]
    _log.info("[causal_engine] distribution_registry loaded.")
except ImportError as _e:
    _log.warning(f"[causal_engine] distribution_registry unavailable: {_e}.")

try:
    from domain_shift import (
        DomainShiftDetector,
        CohortShiftReport,
        GeneShiftResult,
    )
    __all__ += ["DomainShiftDetector", "CohortShiftReport", "GeneShiftResult"]
    _log.info("[causal_engine] domain_shift loaded.")
except ImportError as _e:
    _log.warning(f"[causal_engine] domain_shift unavailable: {_e}.")

try:
    from harmonizer import (
        HarmonizationEngine,
        HarmonizationResult,
        HARMONIZATION_METHODS,
    )
    __all__ += ["HarmonizationEngine", "HarmonizationResult", "HARMONIZATION_METHODS"]
    _log.info("[causal_engine] harmonizer loaded.")
except ImportError as _e:
    _log.warning(f"[causal_engine] harmonizer unavailable: {_e}.")

# ── 4b. Extended flat files: all live directly inside medverify/ ──────────────
# Some of these files were written expecting a harmonization/ sub-package and
# may still contain `from harmonization.distribution_registry import ...`
# internally.  We patch sys.modules BEFORE importing them so that any
# `harmonization.x` reference resolves to the already-loaded flat module `x`.
# This means we never need to touch those files individually.

import importlib as _importlib
import types as _types

def _patch_harmonization_aliases():
    """
    Creates sys.modules entries for harmonization.* so that any file inside
    medverify/ that still does `from harmonization.distribution_registry import`
    resolves to the already-imported flat module instead of failing.
    """
    # Flat module names that live in medverify/ and may be referenced
    # via the old harmonization.X prefix
    _flat_names = [
        "distribution_registry",
        "domain_shift",
        "harmonizer",
    ]
    # Create a dummy harmonization package in sys.modules if not there
    if "harmonization" not in _sys.modules:
        _pkg = _types.ModuleType("harmonization")
        _pkg.__path__ = [_medverify_path]
        _pkg.__package__ = "harmonization"
        _sys.modules["harmonization"] = _pkg

    for _name in _flat_names:
        _alias = f"harmonization.{_name}"
        if _alias not in _sys.modules:
            # Try to get the already-loaded flat module
            _mod = _sys.modules.get(_name)
            if _mod is None:
                try:
                    _mod = _importlib.import_module(_name)
                except ImportError:
                    continue
            _sys.modules[_alias] = _mod
            # Also set as attribute on the dummy package
            setattr(_sys.modules["harmonization"], _name, _mod)

_patch_harmonization_aliases()

try:
    from causal_transferability import CausalStructureTransferability, CSTSResult
    from clinical_generalizability import ClinicalGeneralizabilityAssessor
    from registry import (
        BenchmarkRegistry,
        ReliabilityCertificate,
        BenchmarkSnapshot,
    )
    from external_validation_engine_v2 import (
        ExternalValidationEngineV2,
        ExternalValidationConfig,
    )
    from benchmark_config import (
        BenchmarkConfig,
        default_kirc_benchmark_config,
    )
    __all__ += [
        "CausalStructureTransferability", "CSTSResult",
        "ClinicalGeneralizabilityAssessor",
        "BenchmarkRegistry", "ReliabilityCertificate", "BenchmarkSnapshot",
        "ExternalValidationEngineV2", "ExternalValidationConfig",
        "BenchmarkConfig", "default_kirc_benchmark_config",
    ]
    _log.info(
        "[causal_engine] medverify sub-package loaded "
        "(v1.0 scientific modules active)."
    )
except ImportError as _e:
    _log.warning(
        f"[causal_engine] medverify sub-package not found: {_e}. "
        "v1.0 scientific modules (CSTS, domain shift, harmonization) unavailable. "
        "Ensure medverify/ folder is inside medverify-platform/."
    )