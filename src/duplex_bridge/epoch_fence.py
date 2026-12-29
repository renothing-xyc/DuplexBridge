"""Single-session optimistic version fence with internally authoritative epoch & incarnation.

Fixes ALL v5 GPT/Gemini P0 & P1 findings:
  - Both `incarnation_id` AND `epoch` are tracked internally (`_incarnation_by_seg_obj`,
    `_live_epoch_by_seg_obj`), completely immune to external mutation of `seg.epoch` or
    `seg.incarnation_id`.
  - Monotonic `_global_epoch` guarantees O(1) bounded memory on `_next_epoch_by_id`
    while making epoch collision across segment-ID reuse mathematically impossible.
  - Terminal eviction checks incarnation identity and NEVER evicts an active speculative
    segment's token (eliminates live-token invalidation under heavy traffic).
  - Re-registering an active speculative ID cleanly removes `old_seg`'s internal entries.
"""

from __future__ import annotations

import enum
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple


class SegmentState(enum.Enum):
    SPECULATIVE = "SPECULATIVE"
    COMMITTED = "COMMITTED"
    PLAYED = "PLAYED"
    TRUNCATED = "TRUNCATED"


ALLOWED_TRANSITIONS = {
    SegmentState.SPECULATIVE: {SegmentState.COMMITTED, SegmentState.TRUNCATED},
    SegmentState.COMMITTED: {SegmentState.PLAYED, SegmentState.TRUNCATED},
    SegmentState.PLAYED: set(),
    SegmentState.TRUNCATED: set(),
}

SOURCE_PRIORITY = {
    "": 0,
    "none": 0,
    "fast": 1,
    "partial": 1,
    "sidecar": 2,
    "final": 3,
    "compressed": 3,
    "sidecar_refine": 3,
}


class CancellationToken:
    """Cooperative cancellation handle bound to a single speculative/sidecar task."""

    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled


@dataclass
class PendingSegment:
    segment_id: str
    src_text: str
    ref_text: str
    src_start_ms: float
    src_end_ms: float
    created_ms: float
    state: SegmentState = SegmentState.SPECULATIVE
    epoch: int = 0
    incarnation_id: int = 0
    draft_en: str = ""
    draft_source: str = ""
    draft_ready_ms: float = 0.0
    covers_final: bool = False
    tail_debt_text: str = ""
    terms: List[str] = field(default_factory=list)
    revision_count: int = 0
    sidecar_applied: bool = False
    compressed: bool = False
    guardrail_triggered: bool = False
    committed_ms: Optional[float] = None
    played_end_ms: Optional[float] = None


class EpochFence:
    """Strict optimistic concurrency fence with bounded memory & tamper-proof identity."""

    def __init__(self, max_write_log: int = 2000, max_terminal_retained: int = 256) -> None:
        self._segments: Dict[str, PendingSegment] = {}
        self._global_epoch: int = 0
        self._next_incarnation: int = 1
        self._incarnation_by_seg_obj: Dict[int, int] = {}
        self._live_epoch_by_seg_obj: Dict[int, int] = {}
        self._state_by_seg_obj: Dict[int, SegmentState] = {}
        self._seg_id_by_obj: Dict[int, str] = {}
        # Active token table: (segment_id, epoch) -> incarnation_id (only for LIVE/recent segments)
        self._incarnation_by_epoch: Dict[Tuple[str, int], int] = {}
        # Per-incarnation recorded epochs for exact O(k) cleanup on eviction
        self._epochs_by_inc: Dict[int, List[Tuple[str, int]]] = {}
        # Terminal queue holds (segment_id, incarnation_id) so old records never evict newer incarnations
        self._terminal_order: Deque[Tuple[str, int]] = deque()
        self._max_terminal_retained = max_terminal_retained
        self.write_log: Deque[Tuple[str, int, str]] = deque(maxlen=max_write_log)

        self.accepted_writes: int = 0
        self.stale_writes_dropped: int = 0
        self.sidecar_wins: int = 0
        self.sidecar_text_changed: int = 0
        self.sidecar_timeouts: int = 0
        self.sidecar_rejected_verbose: int = 0
        self.sidecar_rejected_guardrail: int = 0
        self.invalid_transitions_blocked: int = 0
        self.evicted_segments: int = 0

    def _alloc_epoch(self) -> int:
        ep = self._global_epoch
        self._global_epoch += 1
        return ep

    def _drop_inc_epochs(self, inc: int) -> None:
        for key in self._epochs_by_inc.pop(inc, []):
            if self._incarnation_by_epoch.get(key) == inc:
                del self._incarnation_by_epoch[key]

    def register(self, seg: PendingSegment) -> None:
        # Reject identity aliasing if caller mutates seg.segment_id and re-registers same object
        bound_id = self._seg_id_by_obj.get(id(seg))
        if bound_id is not None and bound_id != seg.segment_id:
            raise ValueError(f"Cannot re-register segment object bound to '{bound_id}' under '{seg.segment_id}'")

        # Clean up previous active object's internal bookkeeping if overwriting the same segment_id
        old_seg = self._segments.get(seg.segment_id)
        was_previously_registered = (old_seg is seg) or (seg.incarnation_id > 0)
        if old_seg is not None:
            old_inc = self._incarnation_by_seg_obj.pop(id(old_seg), None)
            self._live_epoch_by_seg_obj.pop(id(old_seg), None)
            self._state_by_seg_obj.pop(id(old_seg), None)
            self._seg_id_by_obj.pop(id(old_seg), None)
            if old_inc is not None:
                self._drop_inc_epochs(old_inc)

        inc = self._next_incarnation
        self._next_incarnation += 1
        ep = self._alloc_epoch()
        seg.incarnation_id = inc
        seg.epoch = ep
        seg.state = SegmentState.SPECULATIVE
        if was_previously_registered:
            # Clear stale draft authority even after intervening replacement or terminal eviction
            seg.draft_en = ""
            seg.draft_source = "none"
            seg.draft_ready_ms = 0.0
            seg.covers_final = False
            seg.sidecar_applied = False
            seg.revision_count = 0
            seg.guardrail_triggered = False
            seg.committed_ms = None
            seg.played_end_ms = None
        self._incarnation_by_seg_obj[id(seg)] = inc
        self._live_epoch_by_seg_obj[id(seg)] = ep
        self._state_by_seg_obj[id(seg)] = SegmentState.SPECULATIVE
        self._seg_id_by_obj[id(seg)] = seg.segment_id
        self._incarnation_by_epoch[(seg.segment_id, ep)] = inc
        self._epochs_by_inc[inc] = [(seg.segment_id, ep)]
        self._segments[seg.segment_id] = seg

    def get(self, segment_id: str) -> Optional[PendingSegment]:
        return self._segments.get(segment_id)

    def incarnation_of(self, segment_id: str) -> Optional[int]:
        seg = self._segments.get(segment_id)
        if seg is None:
            return None
        return self._incarnation_by_seg_obj.get(id(seg))

    def capture_epoch(self, segment_id: str, *, expected_incarnation: Optional[int] = None) -> Optional[int]:
        """Return internally authoritative epoch bound to current immutable incarnation."""
        seg = self._segments.get(segment_id)
        if seg is None:
            return None
        if self._state_by_seg_obj.get(id(seg)) != SegmentState.SPECULATIVE:
            return None
        inc = self._incarnation_by_seg_obj.get(id(seg))
        live_ep = self._live_epoch_by_seg_obj.get(id(seg))
        if inc is None or live_ep is None:
            return None
        if expected_incarnation is not None and inc != expected_incarnation:
            return None
        self._incarnation_by_epoch[(segment_id, live_ep)] = inc
        return live_ep

    def try_update_draft(
        self,
        segment_id: str,
        dispatch_epoch: int,
        new_draft_en: str,
        *,
        source: str = "fast",
        is_sidecar: bool = False,
        covers_final: Optional[bool] = None,
        ready_ms: Optional[float] = None,
        token: Optional[CancellationToken] = None,
    ) -> bool:
        seg = self._segments.get(segment_id)
        if seg is None:
            self.stale_writes_dropped += 1
            return False
        if token is not None and token.cancelled:
            self.stale_writes_dropped += 1
            return False
        if self._state_by_seg_obj.get(id(seg)) != SegmentState.SPECULATIVE:
            self.stale_writes_dropped += 1
            return False

        # Internally authoritative incarnation & live-epoch check (immune to seg.epoch / seg.incarnation_id tampering!)
        live_inc = self._incarnation_by_seg_obj.get(id(seg))
        live_ep = self._live_epoch_by_seg_obj.get(id(seg))
        cap_inc = self._incarnation_by_epoch.get((segment_id, dispatch_epoch))
        if live_inc is None or live_ep is None or cap_inc is None or cap_inc != live_inc:
            self.stale_writes_dropped += 1
            return False

        incoming_prio = SOURCE_PRIORITY.get(source, 1)
        current_prio = SOURCE_PRIORITY.get(seg.draft_source, 0)

        if source != "sidecar_refine" and incoming_prio < current_prio:
            self.stale_writes_dropped += 1
            return False

        if source == "sidecar_refine":
            if live_ep != dispatch_epoch:
                self.stale_writes_dropped += 1
                return False
        elif is_sidecar:
            if current_prio >= SOURCE_PRIORITY["final"] or live_ep != dispatch_epoch:
                self.stale_writes_dropped += 1
                return False
        else:
            authoritative_supersede = (
                incoming_prio >= SOURCE_PRIORITY["final"]
                and current_prio < SOURCE_PRIORITY["final"]
                and not seg.covers_final
                and dispatch_epoch <= live_ep
                and seg.draft_source == "sidecar"
            )
            if live_ep != dispatch_epoch and not authoritative_supersede:
                self.stale_writes_dropped += 1
                return False

        prev_draft = seg.draft_en
        seg.draft_en = new_draft_en
        seg.draft_source = source
        seg.revision_count += 1
        if covers_final is not None:
            seg.covers_final = covers_final
        if ready_ms is not None:
            seg.draft_ready_ms = max(seg.draft_ready_ms, ready_ms)
        self.write_log.append((segment_id, live_ep, source))
        if is_sidecar or source == "sidecar_refine":
            seg.sidecar_applied = True
            self.sidecar_wins += 1
            if new_draft_en.strip() != prev_draft.strip():
                self.sidecar_text_changed += 1
        elif incoming_prio >= SOURCE_PRIORITY["final"] and current_prio < SOURCE_PRIORITY["final"] and seg.sidecar_applied:
            seg.sidecar_applied = False

        new_ep = self._alloc_epoch()
        seg.epoch = new_ep
        self._live_epoch_by_seg_obj[id(seg)] = new_ep
        self._incarnation_by_epoch[(segment_id, new_ep)] = live_inc
        self._epochs_by_inc.setdefault(live_inc, []).append((segment_id, new_ep))
        self.accepted_writes += 1
        return True

    def transition(
        self,
        segment_id: str,
        target: SegmentState,
        *,
        now_ms: Optional[float] = None,
        expected_incarnation: Optional[int] = None,
    ) -> bool:
        seg = self._segments.get(segment_id)
        if seg is None:
            return False
        live_inc = self._incarnation_by_seg_obj.get(id(seg))
        if expected_incarnation is not None and live_inc != expected_incarnation:
            self.invalid_transitions_blocked += 1
            return False
        live_state = self._state_by_seg_obj.get(id(seg), seg.state)
        if target not in ALLOWED_TRANSITIONS[live_state]:
            self.invalid_transitions_blocked += 1
            return False
        seg.state = target
        self._state_by_seg_obj[id(seg)] = target
        new_ep = self._alloc_epoch()
        seg.epoch = new_ep
        self._live_epoch_by_seg_obj[id(seg)] = new_ep
        if live_inc is not None:
            self._incarnation_by_epoch[(segment_id, new_ep)] = live_inc
            self._epochs_by_inc.setdefault(live_inc, []).append((segment_id, new_ep))
        if target == SegmentState.COMMITTED and now_ms is not None:
            seg.committed_ms = now_ms
        if target in (SegmentState.PLAYED, SegmentState.TRUNCATED):
            if target == SegmentState.PLAYED and now_ms is not None:
                seg.played_end_ms = now_ms
            if live_inc is not None:
                self._terminal_order.append((segment_id, live_inc))
            self._evict_excess_terminal()
        return True

    def _evict_excess_terminal(self) -> None:
        # Evict ONLY terminal segments matching exact (segment_id, incarnation_id) — NEVER touch active speculative tokens!
        while len(self._terminal_order) > self._max_terminal_retained:
            old_id, old_inc = self._terminal_order.popleft()
            self._drop_inc_epochs(old_inc)
            seg = self._segments.get(old_id)
            if (
                seg is not None
                and self._incarnation_by_seg_obj.get(id(seg)) == old_inc
                and self._state_by_seg_obj.get(id(seg), seg.state) in (SegmentState.PLAYED, SegmentState.TRUNCATED)
            ):
                self._incarnation_by_seg_obj.pop(id(seg), None)
                self._live_epoch_by_seg_obj.pop(id(seg), None)
                self._state_by_seg_obj.pop(id(seg), None)
                self._seg_id_by_obj.pop(id(seg), None)
                del self._segments[old_id]
                self.evicted_segments += 1

    @property
    def active_segment_count(self) -> int:
        return len(self._segments)
