# ==============================================================================
# MedVerify AI — Leaderboard Persistence Layer
# Module: persistence.py
#
# MAINTAINABILITY / SCALABILITY FIX (v0.9)
# =========================================
# The previous architecture stored the leaderboard in the in-memory
# LEADERBOARD_ARCHETYPES module-level list, mutated via a _ce_module
# commit pattern.  This has three production-breaking problems:
#
#   1. Data evaporates on every Streamlit restart.
#   2. Under multi-worker deployments (--server.numWorkers > 1) each worker
#      holds its own copy of the list — commits in worker A are invisible
#      to workers B and C.
#   3. Concurrent writes race with no locking.
#
# This module provides LeaderboardStore, a JSON-file-backed store that:
#   • Survives restarts (durable JSON on disk).
#   • Uses a file-level lock (fcntl on POSIX, msvcrt on Windows) so concurrent
#     Streamlit workers serialise writes safely.
#   • Seeds from LEADERBOARD_ARCHETYPES on first use.
#   • Exposes a simple load / upsert / reset API that app.py can adopt without
#     touching causal_engine.py internals.
#
# TODO (Scalability path):
#   For deployments with ≥4 workers or remote multi-server setups, replace
#   the JSON backend with SQLite (single-server) or Redis (multi-server).
#   The LeaderboardStore.BACKEND class attribute and the _load/_save methods
#   are the only change points — the public API (load/upsert/reset) is
#   stable across backends.
#
# TODO (Audit trail):
#   Add an append-only audit log alongside the JSON file that records every
#   upsert with a timestamp and the caller identity (Streamlit session ID),
#   so the leaderboard history is reconstructable for regulatory review.
# ==============================================================================

from __future__ import annotations

import copy
import json
import logging
import os
import threading
from datetime import datetime
from typing import List, Dict, Any

log = logging.getLogger("MedVerify.Persistence")

# Lazy import of causal_engine constants to avoid circular imports
def _get_archetypes():
    from causal_engine import LEADERBOARD_ARCHETYPES, NumpyEncoder
    return LEADERBOARD_ARCHETYPES, NumpyEncoder


# ---------------------------------------------------------------------------
# Cross-platform file locking
# ---------------------------------------------------------------------------

def _lock_file(fh):
    """Acquire an exclusive advisory lock on *fh* (platform-aware)."""
    try:
        import fcntl
        fcntl.flock(fh, fcntl.LOCK_EX)
    except ImportError:
        # Windows
        try:
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except Exception:
            pass   # Best-effort on platforms without file locking


def _unlock_file(fh):
    """Release an advisory lock on *fh* (platform-aware)."""
    try:
        import fcntl
        fcntl.flock(fh, fcntl.LOCK_UN)
    except ImportError:
        try:
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# LeaderboardStore
# ---------------------------------------------------------------------------

class LeaderboardStore:
    """
    File-backed leaderboard persistence store.

    All public methods are thread-safe: they acquire the module-level
    ``_LOCK`` before touching the JSON file so multiple Streamlit worker
    threads in the same process do not race.

    Parameters
    ----------
    path : str
        Absolute or relative path to the JSON store file.  The file is
        created (and seeded with LEADERBOARD_ARCHETYPES) if it does not
        exist.

    Examples
    --------
    >>> store = LeaderboardStore("leaderboard.json")
    >>> entries = store.load()
    >>> store.upsert(emv_scores_dict)
    >>> store.reset()   # wipes custom entries, restores archetypes only
    """

    # Thread lock: serialises access within a single process.
    # For multi-process safety the file lock (_lock_file) handles the
    # cross-process case.
    _LOCK = threading.Lock()

    #: Change this to "sqlite" or "redis" when upgrading the backend.
    #: (See module-level TODO for migration guidance.)
    BACKEND: str = "json_file"

    def __init__(self, path: str = "leaderboard.json"):
        self.path = os.path.abspath(path)
        self._ensure_file()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> List[Dict[str, Any]]:
        """
        Returns the full leaderboard as a list of entry dicts.

        Entries are returned in accreditation tier sort order
        (Gold first, Unaccredited last), with user-uploaded models
        appearing before synthetic archetypes within the same tier.
        """
        with self._LOCK:
            entries = self._load()
        return self._sort(entries)

    def upsert(self, entry: Dict[str, Any]) -> None:
        """
        Inserts a new entry or updates an existing one (matched by
        ``model_name``).  The ``upserted_at`` timestamp is always
        refreshed.

        Parameters
        ----------
        entry : dict
            A scores dict from ``evaluate_external_model()`` augmented
            with at least a ``"model_name"`` key.

        Raises
        ------
        ValueError
            If ``entry`` does not contain a ``"model_name"`` key.
        """
        if "model_name" not in entry:
            raise ValueError(
                "Leaderboard entry must contain a 'model_name' key. "
                "Assign one before calling upsert()."
            )
        with self._LOCK:
            entries = self._load()
            entry = copy.deepcopy(entry)
            entry["upserted_at"] = datetime.now().isoformat()

            # Replace existing entry with the same name; append if new
            idx = next(
                (i for i, e in enumerate(entries)
                 if e.get("model_name") == entry["model_name"]),
                None,
            )
            if idx is not None:
                entries[idx] = entry
                log.info(
                    f"[LeaderboardStore] Updated '{entry['model_name']}' "
                    f"→ {entry.get('accreditation_tier', '?')}"
                )
            else:
                entries.append(entry)
                log.info(
                    f"[LeaderboardStore] Inserted '{entry['model_name']}' "
                    f"→ {entry.get('accreditation_tier', '?')}"
                )
            self._save(entries)

    def reset(self) -> None:
        """
        Wipes all user-uploaded entries and restores the store to the
        canonical LEADERBOARD_ARCHETYPES seed data.

        Warning: this is irreversible unless you have a backup of the
        JSON file.
        """
        archetypes, _ = _get_archetypes()
        with self._LOCK:
            self._save(copy.deepcopy(archetypes))
        log.info("[LeaderboardStore] Store reset to archetype seed data.")

    def remove(self, model_name: str) -> bool:
        """
        Removes a single entry by model_name.

        Returns True if the entry was found and removed, False if not found.
        Archetype entries can be removed but will reappear after reset().
        """
        with self._LOCK:
            entries = self._load()
            before = len(entries)
            entries = [e for e in entries if e.get("model_name") != model_name]
            removed = len(entries) < before
            if removed:
                self._save(entries)
                log.info(f"[LeaderboardStore] Removed '{model_name}'.")
            else:
                log.warning(
                    f"[LeaderboardStore] remove('{model_name}'): not found."
                )
        return removed

    def export_json(self) -> str:
        """Returns the full leaderboard as an indented JSON string."""
        _, NumpyEncoder = _get_archetypes()
        entries = self.load()
        return json.dumps(entries, indent=2, cls=NumpyEncoder)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_file(self) -> None:
        """Creates the JSON file seeded with archetypes if it does not exist."""
        if not os.path.exists(self.path):
            archetypes, _ = _get_archetypes()
            self._save(copy.deepcopy(archetypes))
            log.info(
                f"[LeaderboardStore] Created new store at '{self.path}' "
                f"with {len(archetypes)} archetype seed entries."
            )

    def _load(self) -> List[Dict[str, Any]]:
        """
        Reads and returns the JSON list from disk.
        Uses an exclusive file lock to prevent torn reads.
        """
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                _lock_file(fh)
                try:
                    data = json.load(fh)
                finally:
                    _unlock_file(fh)
            if not isinstance(data, list):
                log.error(
                    "[LeaderboardStore] Store file is not a JSON list — "
                    "resetting to archetypes."
                )
                archetypes, _ = _get_archetypes()
                return copy.deepcopy(archetypes)
            return data
        except (json.JSONDecodeError, OSError) as exc:
            log.error(
                f"[LeaderboardStore] Could not read store file: {exc}. "
                "Falling back to in-memory archetypes."
            )
            archetypes, _ = _get_archetypes()
            return copy.deepcopy(archetypes)

    def _save(self, entries: List[Dict[str, Any]]) -> None:
        """
        Atomically writes *entries* to the JSON file.

        Uses a write-to-temp-then-rename strategy so a crash mid-write
        never corrupts the existing store (atomic on POSIX; near-atomic
        on Windows where rename may briefly fail if the target is locked).
        """
        _, NumpyEncoder = _get_archetypes()
        tmp_path = self.path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                _lock_file(fh)
                try:
                    json.dump(entries, fh, indent=2, cls=NumpyEncoder)
                finally:
                    _unlock_file(fh)
            os.replace(tmp_path, self.path)
        except OSError as exc:
            log.error(f"[LeaderboardStore] Save failed: {exc}")
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    @staticmethod
    def _sort(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Sorts entries by:
          1. Accreditation tier (Gold=0, Unaccredited=3)
          2. is_archetype (user models first within same tier)
          3. model_name (alphabetical tiebreaker)
        """
        from causal_engine import TIER_SORT_ORDER
        def _key(e):
            tier_rank = TIER_SORT_ORDER.get(e.get("accreditation_tier", ""), 99)
            is_arch   = int(e.get("is_archetype", False))
            name      = e.get("model_name", "")
            return (tier_rank, is_arch, name)
        return sorted(entries, key=_key)


# ---------------------------------------------------------------------------
# Streamlit-aware singleton accessor
# ---------------------------------------------------------------------------

_DEFAULT_STORE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "leaderboard_store.json",
)

_singleton: "LeaderboardStore | None" = None
_singleton_lock = threading.Lock()


def get_leaderboard_store(path: str = _DEFAULT_STORE_PATH) -> LeaderboardStore:
    """
    Returns the process-level singleton LeaderboardStore.

    In Streamlit, this is called once per worker process at import time.
    All Streamlit sessions within the same worker share the singleton,
    and the file lock ensures cross-worker safety.

    Usage in app.py::

        from persistence import get_leaderboard_store
        store = get_leaderboard_store()
        entries = store.load()
        store.upsert(emv_scores)
    """
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = LeaderboardStore(path)
    return _singleton