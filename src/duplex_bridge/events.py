"""Strict non-anticipatory event types, physical dependency tracking, and tail-coverage ledger.

Fixes:
  - Chronological online events expose NO future/oracle flags.
  - Every committed partial creates a mandatory tail-coverage obligation until final text is emitted.
  - Overlapping partials track the longest covered prefix so tails are never duplicated.
  - Empty final commits do NOT mark coverage complete unless the prior prefix already covered full final.
  - `CausalDependencyTracker.assert_order()` enforces monotonic commit timestamps.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set


class EventKind(enum.Enum):
    PARTIAL_READY = "PARTIAL_READY"
    FINAL_READY = "FINAL_READY"
    LISTENER_UTTERANCE = "LISTENER_UTTERANCE"


@dataclass(frozen=True)
class StreamEvent:
    """An observation that becomes visible ONLY at `arrival_ms`."""

    event_id: str
    seq_idx: int
    unit_id: str
    kind: EventKind
    arrival_ms: float
    src_start_ms: float
    src_end_ms: float
    text: str
    ref_text: str = ""
    terms: tuple[str, ...] = ()
    is_final: bool = False


class CausalDependencyTracker:
    """Models real single-resource serialization, strict causality, and monotonic commits."""

    def __init__(self) -> None:
        self.worker_free_at: Dict[str, float] = {}
        self.last_commit_ms: float = 0.0
        self.max_committed_order: int = -1
        self.source_order_violations: int = 0
        self.causal_violations: int = 0
        self.violation_details: List[str] = []

    def schedule(
        self,
        worker: str,
        *,
        input_ready_ms: float,
        latency_ms: float,
        dep_ready_ms: float = 0.0,
        serialize: bool = True,
    ) -> tuple[float, float]:
        """Return `(start_ms, finish_ms)` respecting data dependency and worker queueing."""
        earliest = max(input_ready_ms, dep_ready_ms)
        if serialize:
            earliest = max(earliest, self.worker_free_at.get(worker, 0.0))
        finish = earliest + max(0.0, latency_ms)
        if serialize:
            self.worker_free_at[worker] = finish
        return earliest, finish

    def assert_order(
        self,
        label: str,
        commit_ms: float,
        required_ready_ms: float,
        play_start_ms: float,
        tts_proc_ms: float,
        *,
        unit_order: Optional[int] = None,
    ) -> bool:
        monotonic_ok = (commit_ms + 1e-6 >= self.last_commit_ms)
        order_ok = True if unit_order is None else (unit_order >= self.max_committed_order)
        if not order_ok:
            self.source_order_violations += 1
        ok = (
            monotonic_ok
            and order_ok
            and (commit_ms + 1e-6 >= required_ready_ms)
            and (play_start_ms + 1e-6 >= commit_ms + tts_proc_ms)
        )
        if not ok:
            self.causal_violations += 1
            self.violation_details.append(
                f"{label}: commit={commit_ms:.1f} (prev={self.last_commit_ms:.1f}) req={required_ready_ms:.1f} "
                f"play={play_start_ms:.1f} commit+tts={commit_ms + tts_proc_ms:.1f} "
                f"order={unit_order} max_order={self.max_committed_order}"
            )
        self.last_commit_ms = max(self.last_commit_ms, commit_ms)
        if unit_order is not None:
            self.max_committed_order = max(self.max_committed_order, unit_order)
        return ok


@dataclass
class CoverageRecord:
    unit_id: str
    final_src_text: str
    committed_src_prefix: str = ""
    final_covered: bool = False
    tail_emitted: bool = False
    emitted_texts: List[str] = field(default_factory=list)


class CoverageLedger:
    """Tracks mandatory clause coverage so NO harness can cheat latency by dropping tails."""

    def __init__(self) -> None:
        self.records: Dict[str, CoverageRecord] = {}

    def record_commit(
        self,
        unit_id: str,
        src_text: str,
        hyp_text: str,
        *,
        is_final: bool,
        is_tail: bool = False,
    ) -> None:
        rec = self.records.get(unit_id)
        if rec is None:
            rec = CoverageRecord(unit_id=unit_id, final_src_text=src_text if is_final else "")
            self.records[unit_id] = rec
        clean_src = (src_text or "").strip()
        clean_hyp = (hyp_text or "").strip()

        if is_final:
            rec.final_src_text = src_text
            if clean_hyp:
                rec.final_covered = True
                if len(clean_src) >= len(rec.committed_src_prefix):
                    rec.committed_src_prefix = clean_src
            elif rec.committed_src_prefix.strip() == clean_src and clean_src and rec.emitted_texts:
                # Only mark covered on empty hyp when prior committed prefix already matched full final
                rec.final_covered = True
        elif not is_tail:
            # Keep longest covered prefix across overlapping partials (fixes GPT P1-3)
            if clean_hyp and len(clean_src) > len(rec.committed_src_prefix):
                rec.committed_src_prefix = clean_src

        if is_tail and clean_hyp:
            rec.tail_emitted = True
            rec.final_covered = True
            if len(clean_src) >= len(rec.committed_src_prefix):
                rec.committed_src_prefix = clean_src

        if clean_hyp:
            rec.emitted_texts.append(clean_hyp)

    def missing_tail_for(self, unit_id: str, final_src_text: str) -> Optional[str]:
        """Return remaining untranslated source tail if a partial was already committed."""
        rec = self.records.get(unit_id)
        if rec is None or rec.final_covered:
            return None
        prefix = rec.committed_src_prefix.strip()
        full = (final_src_text or "").strip()
        if not prefix:
            return full if full else None
        if full == prefix:
            return None
        if full.startswith(prefix):
            tail = full[len(prefix):].strip()
            return tail if tail else None
        return full

    def summary(
        self,
        total_units: int,
        *,
        expected_unit_ids: Optional[Iterable[str]] = None,
    ) -> Dict[str, float]:
        if expected_unit_ids is not None:
            exp_set: Set[str] = set(expected_unit_ids)
            denom = max(1, len(exp_set))
            covered = sum(1 for uid in exp_set if (uid in self.records and self.records[uid].final_covered))
        else:
            denom = max(1, total_units)
            covered = sum(1 for r in self.records.values() if r.final_covered)
        return {
            "total_units": denom,
            "covered_units": covered,
            "unit_coverage_ratio": round(covered / denom, 4),
            "tail_compensations_emitted": sum(1 for r in self.records.values() if r.tail_emitted),
        }
