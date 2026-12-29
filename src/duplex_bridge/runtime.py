"""Strict head-of-line monotonic discrete-event DuplexBridge runtime.

Fixes ALL v3 P0/P1 findings:
  - Enforces strict head-of-line source-order commits (`pending_order` FIFO + `source_order_violations == 0`).
  - Exact-match final coverage in missed-revision branch (fixes GPT P1-3).
  - Timely, non-verbose, `FactGuardrail`-verified `sidecar_refine` refinements genuinely win
    on same-incarnation `SPECULATIVE` final drafts (fixes GPT P1-1 / Gemini P1-2).
  - Explicit guardrail failure policy: records `guardrail_unresolved` and `guardrail_verified=False`
    when faithful fallback also fails validation.
  - Consistent `eval_ref_map` passed into `summarize_play_events()` so BLEU/chrF evaluate against
    100% identical reference sets across all frameworks (fixes GPT P1-6).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .audio_clock import PlayEvent
from .epoch_fence import CancellationToken, EpochFence, PendingSegment, SegmentState
from .events import CausalDependencyTracker, CoverageLedger, EventKind, StreamEvent
from .primitives import BackpressureController, FactGuardrail, extract_pinned_slots, has_incomplete_numeric_boundary


@dataclass
class DuplexBridgeConfig:
    """Feature flags cleanly enabling exact single-variable ablations."""

    use_adaptive_bp: bool = True
    use_jit_shadow: bool = True
    use_sidecar: bool = True
    use_guardrail: bool = True
    fixed_speed: Optional[float] = None
    fixed_gap_ms: Optional[float] = None
    fixed_compress_thresh_ms: Optional[float] = None
    wait_for_final: bool = False
    max_shadow_hold_ms: float = 2500.0
    min_partial_hold_ms: float = 550.0
    est_tts_proc_ms: float = 65.0
    natural_sentence_pause_ms: float = 450.0
    natural_clause_pause_ms: float = 200.0
    l1_enter_ms: float = 1100.0
    l2_enter_ms: float = 4500.0
    hysteresis_ms: float = 450.0
    serialize_llm_worker: bool = True
    label: str = "DuplexBridge"


@dataclass
class SessionMetrics:
    label: str
    events: List[PlayEvent]
    summary: Dict
    trace: List[Dict] = field(default_factory=list)


class DuplexBridgeSession:
    """Single-session real-time harness consuming strictly ordered `StreamEvent`s."""

    def __init__(
        self,
        config: DuplexBridgeConfig,
        *,
        translate_fn: Callable[[str, str, Tuple[str, ...]], Tuple[str, float]],
        sidecar_fn: Optional[Callable[[str, str, Tuple[str, ...]], Tuple[str, float]]] = None,
        tts_fn: Callable[[str, float], Tuple[np.ndarray, float, float]],
        spike_map: Optional[Dict[str, float]] = None,
    ) -> None:
        self.cfg = config
        self.translate_fn = translate_fn
        self.sidecar_fn = sidecar_fn
        self.tts_fn = tts_fn
        self.spike_map = spike_map or {}

        self.bp = BackpressureController(
            l1_enter_ms=config.l1_enter_ms,
            l2_enter_ms=config.l2_enter_ms,
            hysteresis_ms=config.hysteresis_ms,
        )
        self.guard = FactGuardrail()
        self.fence = EpochFence()
        self.deps = CausalDependencyTracker()
        self.coverage = CoverageLedger()

        self.cursor_end_ms: float = 0.0
        self.last_sentence_end: bool = True
        self.history_b: List[Tuple[float, float]] = []
        self.events: List[PlayEvent] = []
        self.trace: List[Dict] = []

        self.flicker_total: int = 0
        self.flicker_suppressed: int = 0
        self.flicker_leaks: int = 0
        self.corrupted_partial_leaks: int = 0
        self.corrupted_audible_before_final: int = 0
        self.compressed_count: int = 0
        self.shadow_hidden_compresses: int = 0
        self.guardrail_triggers: int = 0
        self.guardrail_fallback_incomplete: int = 0
        self.guardrail_unresolved: int = 0
        self.sidecar_calls: int = 0
        self.last_commit_ms: float = 0.0
        self._committed_partial_info: Dict[str, Tuple[str, float]] = {}

    def _backlog_ms(self, now_ms: float) -> float:
        return max(0.0, self.cursor_end_ms - now_ms)

    def _backlog_rate(self, now_ms: float, window_ms: float = 15000.0) -> float:
        cur = self._backlog_ms(now_ms)
        if not self.history_b:
            return 0.0
        pts = [(t, b) for t, b in self.history_b if now_ms - window_ms <= t <= now_ms]
        t0, b0 = pts[0] if len(pts) >= 2 else self.history_b[0]
        dt = now_ms - t0
        return ((cur - b0) / dt) if dt >= 500.0 else 0.0

    def _peek_gap_ms(self) -> float:
        if self.cfg.fixed_gap_ms is not None:
            return self.cfg.fixed_gap_ms
        if not self.cfg.use_adaptive_bp:
            return 240.0
        return self.bp.current_action().silence_gap_ms

    def _decide_action(self, now_ms: float) -> Tuple[float, float, bool, int]:
        if self.cfg.fixed_speed is not None:
            comp = (
                self._backlog_ms(now_ms) >= self.cfg.fixed_compress_thresh_ms
                if self.cfg.fixed_compress_thresh_ms is not None
                else False
            )
            return self.cfg.fixed_speed, (self.cfg.fixed_gap_ms or 120.0), comp, (2 if comp else 0)
        if not self.cfg.use_adaptive_bp:
            return 1.0, 240.0, False, 0
        act = self.bp.decide(self._backlog_ms(now_ms), self._backlog_rate(now_ms))
        return act.speed_ratio, act.silence_gap_ms, act.should_compress, act.level

    def _compute_deadline(self, seg: PendingSegment, min_commit_ms: float = 0.0) -> float:
        base = max(seg.draft_ready_ms, min_commit_ms, self.last_commit_ms + (0.5 if self.events else 0.0))
        if not self.cfg.use_jit_shadow:
            return base
        gap_p = self._peek_gap_ms()
        target_play = (self.cursor_end_ms + gap_p) if self.events else (seg.draft_ready_ms + self.cfg.est_tts_proc_ms)
        jit_deadline = target_play - self.cfg.est_tts_proc_ms
        if not seg.covers_final and self.cfg.min_partial_hold_ms > 0.0:
            jit_deadline = max(jit_deadline, seg.created_ms + self.cfg.min_partial_hold_ms)
        capped = min(jit_deadline, seg.draft_ready_ms + self.cfg.max_shadow_hold_ms)
        return max(base, capped)

    def _apply_guardrail(
        self,
        src_text: str,
        cand_en: str,
        terms: Tuple[str, ...],
        input_ready_ms: float,
        *,
        allow_fallback: bool = True,
    ) -> Tuple[str, float, bool, str]:
        """Validate candidate against FactGuardrail; return `(text, ready_ms, triggered, status)`."""
        if not self.cfg.use_guardrail:
            return cand_en, input_ready_ms, False, "unchecked"
        slots = extract_pinned_slots(src_text, list(terms))
        if self.guard.check(slots, cand_en)[0]:
            return cand_en, input_ready_ms, False, "verified"
        if not allow_fallback:
            self.guardrail_triggers += 1
            self.guardrail_unresolved += 1
            return cand_en, input_ready_ms, True, "unresolved"
        fb_text, fb_lat = self.translate_fn(src_text, "faithful", terms)
        _, fb_ready = self.deps.schedule(
            "llm_fast",
            input_ready_ms=input_ready_ms,
            latency_ms=fb_lat,
            serialize=self.cfg.serialize_llm_worker,
        )
        self.guardrail_triggers += 1
        chosen = fb_text or cand_en
        ok = self.guard.check(slots, chosen)[0]
        if not ok:
            self.guardrail_fallback_incomplete += 1
            self.guardrail_unresolved += 1
            return chosen, fb_ready, True, "unresolved"
        return chosen, fb_ready, True, "verified"

    def _enqueue_playout(
        self,
        *,
        unit_id: str,
        unit_order: int,
        src_start_ms: float,
        src_end_ms: float,
        commit_ms: float,
        required_ready_ms: float,
        src_text: str,
        ref_text: str,
        hyp_text: str,
        speed_ratio: float,
        silence_gap_ms: float,
        is_final: bool,
        is_tail: bool = False,
        guardrail_status: str = "unchecked",
    ) -> PlayEvent:
        commit_ms = max(commit_ms, required_ready_ms, self.last_commit_ms)
        pcm, dur_ms, tts_proc_ms = self.tts_fn(hyp_text, speed_ratio)
        ready_ms = commit_ms + tts_proc_ms
        has_prior = len(self.events) > 0
        src_gap = max(0.0, src_start_ms - self.events[-1].src_end_ms) if has_prior else 0.0
        desired_start = max(ready_ms, self.cursor_end_ms + (silence_gap_ms if has_prior else 0.0))
        gap_before = (desired_start - self.cursor_end_ms) if has_prior else 0.0
        allowed = (self.cfg.natural_sentence_pause_ms if self.last_sentence_end else self.cfg.natural_clause_pause_ms) + src_gap
        excess = max(0.0, gap_before - allowed) if has_prior else 0.0
        stall = has_prior and (ready_ms > self.cursor_end_ms + allowed)

        play_start = desired_start
        play_end = play_start + dur_ms
        self.cursor_end_ms = play_end
        self.last_commit_ms = max(self.last_commit_ms, commit_ms)
        self.last_sentence_end = (hyp_text or "").strip().endswith((".", "?", "!", "…"))
        self.history_b.append((commit_ms, self._backlog_ms(commit_ms)))

        self.deps.assert_order(
            unit_id, commit_ms, required_ready_ms, play_start, tts_proc_ms, unit_order=unit_order
        )
        self.coverage.record_commit(unit_id, src_text, hyp_text, is_final=is_final, is_tail=is_tail)

        ev = PlayEvent(
            unit_id=unit_id,
            src_start_ms=src_start_ms,
            src_end_ms=src_end_ms,
            commit_ms=commit_ms,
            tts_proc_ms=tts_proc_ms,
            play_start_ms=play_start,
            play_end_ms=play_end,
            hyp_text=hyp_text,
            ref_text=ref_text,
            speed_ratio=speed_ratio,
            excess_pause_ms=excess,
            is_stall=stall,
            is_tail_followup=is_tail,
            pcm=pcm,
        )
        self.events.append(ev)
        self.trace.append({
            "unit_id": unit_id,
            "is_final": is_final,
            "is_tail": is_tail,
            "commit_ms": round(commit_ms, 1),
            "required_ready_ms": round(required_ready_ms, 1),
            "play_start_ms": round(play_start, 1),
            "play_end_ms": round(play_end, 1),
            "speed": speed_ratio,
            "hyp_len": len(hyp_text),
            "guardrail_status": guardrail_status,
            "guardrail_verified": guardrail_status == "verified",
            "hyp_text": hyp_text,
        })
        return ev

    async def run_stream(self, stream: List[StreamEvent]) -> SessionMetrics:
        """Process events with head-of-line source-order & monotonic deadline guarantees."""
        active_segs: Dict[str, PendingSegment] = {}
        active_sidecar_meta: Dict[str, Dict] = {}
        seg_deadlines: Dict[str, float] = {}
        pending_order: List[str] = []
        unresolved_tails: List[str] = []  # units whose partial committed while awaiting FINAL_READY
        expected_final_ids: List[str] = []
        eval_ref_map: Dict[str, str] = {}
        # Strictly causal online ordering: NEVER peek ahead at future stream events!
        # Assign order indices incrementally as units are FIRST observed in arrival order.
        unit_order_map: Dict[str, int] = {}
        seen_final_ids: set[str] = set()
        committed_partial_hyp: Dict[str, str] = {}
        observed_unit_meta: Dict[str, Tuple[float, int]] = {}
        max_seen_arrival_ms: float = 0.0

        def _ensure_unit_order(uid: str) -> int:
            ord_idx = unit_order_map.get(uid)
            if ord_idx is None:
                ord_idx = len(unit_order_map)
                unit_order_map[uid] = ord_idx
            return ord_idx

        def _has_earlier_blocker(uid: str) -> bool:
            target_ord = unit_order_map[uid]
            if unresolved_tails and min(unit_order_map[u] for u in unresolved_tails) < target_ord:
                return True
            if self.cfg.wait_for_final:
                for u, u_ord in unit_order_map.items():
                    if u_ord < target_ord and u not in seen_final_ids:
                        return True
            return False

        def refresh_deadlines(floor_ms: float) -> None:
            for uid in pending_order:
                s = active_segs.get(uid)
                if s is not None and s.state == SegmentState.SPECULATIVE:
                    seg_deadlines[uid] = self._compute_deadline(s, min_commit_ms=floor_ms)

        def record_partial_leak_stats(uid: str, final_src: str, final_arrival_ms: float) -> None:
            info = self._committed_partial_info.get(uid)
            if info is None:
                return
            prefix, play_start_ms = info
            if final_src.strip() != prefix.strip():
                self.flicker_total += 1
                self.flicker_leaks += 1
                if not final_src.strip().startswith(prefix.strip()):
                    self.corrupted_partial_leaks += 1
                    if play_start_ms < final_arrival_ms:
                        self.corrupted_audible_before_final += 1

        async def commit_unit(uid: str, deadline_ms: float) -> None:
            seg = active_segs.get(uid)
            if seg is None or seg.state != SegmentState.SPECULATIVE:
                seg_deadlines.pop(uid, None)
                if uid in pending_order:
                    pending_order.remove(uid)
                return

            commit_t = max(deadline_ms, seg.draft_ready_ms, self.last_commit_ms + (0.5 if self.events else 0.0))
            speed, gap_ms, _, level = self._decide_action(commit_t)
            required_ready = seg.draft_ready_ms

            sc_meta = active_sidecar_meta.pop(uid, None)
            if sc_meta is not None:
                tok: CancellationToken = sc_meta["token"]
                sc_ready: float = sc_meta["ready_ms"]
                sc_epoch: int = sc_meta["dispatch_epoch"]
                sc_text: str = sc_meta["text"]
                if sc_ready <= commit_t:
                    # Mild length budget allowing genuinely useful concise/quality refinements to win
                    max_allowed = int(len(seg.draft_en) * (1.05 if level >= 2 else 1.15)) + 4
                    if len(sc_text) > max_allowed:
                        self.fence.sidecar_rejected_verbose += 1
                    elif not sc_text.strip():
                        pass
                    elif self.cfg.use_guardrail and not self.guard.check(extract_pinned_slots(seg.src_text, seg.terms), sc_text)[0]:
                        self.fence.sidecar_rejected_guardrail += 1
                    else:
                        ok = self.fence.try_update_draft(
                            uid,
                            sc_epoch,
                            sc_text,
                            source="sidecar_refine" if seg.covers_final else "sidecar",
                            is_sidecar=True,
                            covers_final=sc_meta["covers_final"],
                            ready_ms=sc_ready,
                            token=tok,
                        )
                        if ok:
                            required_ready = max(required_ready, sc_ready)
                else:
                    tok.cancel()
                    self.fence.sidecar_timeouts += 1

            final_text = seg.draft_en
            g_status = "unchecked"
            if self.cfg.use_guardrail:
                # Validate EVERY output (compressed with fallback, faithful without extra redundant call!)
                final_text, fb_ready, triggered, g_status = self._apply_guardrail(
                    seg.src_text,
                    final_text,
                    tuple(seg.terms),
                    seg.draft_ready_ms,
                    allow_fallback=seg.compressed,
                )
                if triggered and seg.compressed:
                    required_ready = max(required_ready, fb_ready)
                    commit_t = max(commit_t, fb_ready)
                    seg.guardrail_triggered = True
            if seg.compressed and not seg.guardrail_triggered:
                self.compressed_count += 1
                target_play = (self.cursor_end_ms + gap_ms) if self.events else (seg.draft_ready_ms + self.cfg.est_tts_proc_ms)
                if required_ready <= target_play - self.cfg.est_tts_proc_ms:
                    self.shadow_hidden_compresses += 1

            self.fence.transition(uid, SegmentState.COMMITTED, now_ms=commit_t)
            pev = self._enqueue_playout(
                unit_id=uid,
                unit_order=unit_order_map[uid],
                src_start_ms=seg.src_start_ms,
                src_end_ms=seg.src_end_ms,
                commit_ms=commit_t,
                required_ready_ms=required_ready,
                src_text=seg.src_text,
                ref_text=seg.ref_text,
                hyp_text=final_text,
                speed_ratio=speed,
                silence_gap_ms=gap_ms,
                is_final=seg.covers_final,
                guardrail_status=g_status,
            )
            if not seg.covers_final:
                self._committed_partial_info[uid] = (seg.src_text, pev.play_start_ms)
                committed_partial_hyp[uid] = final_text
                if uid not in unresolved_tails:
                    unresolved_tails.append(uid)
            self.fence.transition(uid, SegmentState.PLAYED, now_ms=self.cursor_end_ms)
            active_segs.pop(uid, None)
            seg_deadlines.pop(uid, None)
            if uid in pending_order:
                pending_order.remove(uid)

        async def flush_earlier_than(target_uid: str, floor_ms: float) -> None:
            target_ord = unit_order_map[target_uid]
            while pending_order and unit_order_map[pending_order[0]] < target_ord:
                h = pending_order[0]
                if _has_earlier_blocker(h):
                    break
                due = max(seg_deadlines[h], active_segs[h].draft_ready_ms, floor_ms)
                await commit_unit(h, due)
                refresh_deadlines(self.last_commit_ms)

        async def emit_tail(ev: StreamEvent, tail_src: str, min_ready_ms: float = 0.0) -> None:
            await flush_earlier_than(ev.unit_id, ev.arrival_ms)
            speed, gap_ms, should_comp, _ = self._decide_action(max(ev.arrival_ms, min_ready_ms))
            mode = "concise" if should_comp else "faithful"
            # Check ONLY terms actually present in `tail_src` (fixes Gemini v4 P1-1!)
            tail_terms = tuple(t for t in ev.terms if t and t in tail_src)
            t_hyp, t_lat = self.translate_fn(tail_src, mode, tail_terms)
            _, t_ready = self.deps.schedule(
                "llm_fast",
                input_ready_ms=ev.arrival_ms,
                latency_ms=t_lat,
                serialize=self.cfg.serialize_llm_worker,
            )
            g_status = "unchecked"
            if self.cfg.use_guardrail:
                t_hyp, t_ready, _, g_status = self._apply_guardrail(
                    tail_src, t_hyp, tail_terms, t_ready, allow_fallback=(mode == "concise")
                )
                # Cross-boundary check: verify assembled (partial + tail) satisfies full-source slots!
                full_slots = extract_pinned_slots(ev.text, list(ev.terms))
                prev_hyp = committed_partial_hyp.get(ev.unit_id, "")
                if full_slots and not self.guard.check(full_slots, f"{prev_hyp} {t_hyp}".strip())[0]:
                    if g_status == "verified":
                        self.guardrail_unresolved += 1
                    g_status = "unresolved"
            commit_t = max(t_ready, self.last_commit_ms + (0.5 if self.events else 0.0))
            self._enqueue_playout(
                unit_id=ev.unit_id,
                unit_order=unit_order_map[ev.unit_id],
                src_start_ms=ev.src_start_ms,
                src_end_ms=ev.src_end_ms,
                commit_ms=commit_t,
                required_ready_ms=t_ready,
                src_text=ev.text,
                ref_text=ev.ref_text,
                hyp_text=t_hyp,
                speed_ratio=speed,
                silence_gap_ms=gap_ms,
                is_final=True,
                is_tail=True,
                guardrail_status=g_status,
            )
            if ev.unit_id in unresolved_tails:
                unresolved_tails.remove(ev.unit_id)

        def spawn_sidecar_if_eligible(seg_cur: PendingSegment, ev: StreamEvent) -> None:
            if not (self.cfg.use_sidecar and self.sidecar_fn is not None):
                return
            if not (ev.terms or len(ev.text) >= 20):
                return
            self.sidecar_calls += 1
            disp_ep = self.fence.capture_epoch(ev.unit_id)
            if disp_ep is None:
                return
            sc_text, sc_lat = self.sidecar_fn(seg_cur.src_text, seg_cur.draft_en, ev.terms)
            spike_add = self.spike_map.get(ev.unit_id, 0.0)
            _, sc_ready = self.deps.schedule(
                "llm_sidecar",
                input_ready_ms=seg_cur.draft_ready_ms,
                latency_ms=sc_lat + spike_add,
                dep_ready_ms=seg_cur.draft_ready_ms,
                serialize=True,
            )
            active_sidecar_meta[ev.unit_id] = {
                "token": CancellationToken(),
                "dispatch_epoch": disp_ep,
                "text": sc_text,
                "ready_ms": sc_ready,
                "covers_final": seg_cur.covers_final,
            }

        for ev_idx, ev in enumerate(stream):
            max_seen_arrival_ms = max(max_seen_arrival_ms, ev.arrival_ms)
            # Strict head-of-line monotonic deadline drain — never overtake an unresolved tail
            # or an earlier unseen final when `wait_for_final=True`!
            while pending_order:
                head_uid = pending_order[0]
                if _has_earlier_blocker(head_uid):
                    break
                due_ms = seg_deadlines[head_uid]
                if due_ms > ev.arrival_ms:
                    break
                await commit_unit(head_uid, due_ms)
                refresh_deadlines(due_ms)

            if ev.kind == EventKind.LISTENER_UTTERANCE:
                continue

            if ev.kind in (EventKind.PARTIAL_READY, EventKind.FINAL_READY):
                _ensure_unit_order(ev.unit_id)
                prev_m = observed_unit_meta.get(ev.unit_id)
                if prev_m is None:
                    observed_unit_meta[ev.unit_id] = (ev.src_start_ms, ev_idx)
                else:
                    observed_unit_meta[ev.unit_id] = (min(prev_m[0], ev.src_start_ms), prev_m[1])
            if ev.kind == EventKind.FINAL_READY:
                expected_final_ids.append(ev.unit_id)
                if ev.ref_text:
                    eval_ref_map[ev.unit_id] = ev.ref_text

            if ev.kind == EventKind.PARTIAL_READY:
                if self.cfg.wait_for_final:
                    continue
                if ev.unit_id in self._committed_partial_info:
                    # Partial already committed earlier for this unit — skip before invoking llm_fast!
                    continue
                _, _, should_comp, _ = (
                    self._decide_action(ev.arrival_ms)
                    if (self.cfg.use_adaptive_bp or self.cfg.fixed_compress_thresh_ms is not None)
                    else (1.0, 240.0, False, 0)
                )
                mode = "concise" if should_comp else "faithful"
                existing_p = active_segs.get(ev.unit_id)
                if existing_p is not None and existing_p.src_text.strip() == ev.text.strip() and existing_p.compressed == (mode == "concise"):
                    # Identical speculative interim already drafted — skip duplicate translation work!
                    continue
                hyp, lat = self.translate_fn(ev.text, mode, ev.terms)
                _, ready_ms = self.deps.schedule(
                    "llm_fast",
                    input_ready_ms=ev.arrival_ms,
                    latency_ms=lat,
                    serialize=self.cfg.serialize_llm_worker,
                )
                if existing_p is not None:
                    # Update existing speculative unit in-place — NEVER append duplicate to pending_order! (fixes GPT v4 P0-1)
                    ep_p = self.fence.capture_epoch(ev.unit_id)
                    existing_p.src_text = ev.text
                    existing_p.src_end_ms = ev.src_end_ms
                    existing_p.terms = list(ev.terms)
                    existing_p.compressed = (mode == "concise")
                    if ep_p is not None:
                        self.fence.try_update_draft(ev.unit_id, ep_p, hyp, source="partial", covers_final=False, ready_ms=ready_ms)
                    seg_deadlines[ev.unit_id] = self._compute_deadline(existing_p, min_commit_ms=ev.arrival_ms)
                else:
                    seg = PendingSegment(
                        segment_id=ev.unit_id,
                        src_text=ev.text,
                        ref_text=ev.ref_text,
                        src_start_ms=ev.src_start_ms,
                        src_end_ms=ev.src_end_ms,
                        created_ms=ev.arrival_ms,
                        terms=list(ev.terms),
                        compressed=(mode == "concise"),
                    )
                    self.fence.register(seg)
                    ep = self.fence.capture_epoch(ev.unit_id)
                    assert ep is not None
                    self.fence.try_update_draft(
                        ev.unit_id, ep, hyp, source="partial", covers_final=False, ready_ms=ready_ms
                    )
                    active_segs[ev.unit_id] = seg
                    pending_order.append(ev.unit_id)
                    pending_order.sort(key=lambda u: unit_order_map[u])
                    seg_deadlines[ev.unit_id] = self._compute_deadline(seg, min_commit_ms=ev.arrival_ms)
                if not self.cfg.use_jit_shadow and not _has_earlier_blocker(ev.unit_id):
                    await flush_earlier_than(ev.unit_id, ev.arrival_ms)
                    if not _has_earlier_blocker(ev.unit_id):
                        await commit_unit(ev.unit_id, seg_deadlines[ev.unit_id])
                        refresh_deadlines(self.last_commit_ms)

            elif ev.kind == EventKind.FINAL_READY:
                seen_final_ids.add(ev.unit_id)
                existing = active_segs.get(ev.unit_id)

                # Case 1: Partial already committed before final arrived -> mandatory tail debt
                if existing is None and ev.unit_id in self.coverage.records:
                    record_partial_leak_stats(ev.unit_id, ev.text, ev.arrival_ms)
                    info = self._committed_partial_info.get(ev.unit_id)
                    if info is not None and has_incomplete_numeric_boundary(info[0], ev.text):
                        tail_src = ev.text
                    else:
                        tail_src = self.coverage.missing_tail_for(ev.unit_id, ev.text)
                    if tail_src:
                        await emit_tail(ev, tail_src)
                    else:
                        self.coverage.record_commit(ev.unit_id, ev.text, "", is_final=True, is_tail=False)
                        if ev.unit_id in unresolved_tails:
                            unresolved_tails.remove(ev.unit_id)
                    refresh_deadlines(ev.arrival_ms)
                    continue

                # Case 2: Partial still SPECULATIVE inside JIT shadow window -> real revision race
                if existing is not None:
                    deadline = seg_deadlines[ev.unit_id]
                    is_changed = existing.src_text.strip() != ev.text.strip()
                    mode = "concise" if existing.compressed else "faithful"
                    rev_hyp, rev_lat = self.translate_fn(ev.text, mode, ev.terms)
                    _, rev_ready = self.deps.schedule(
                        "llm_fast",
                        input_ready_ms=ev.arrival_ms,
                        latency_ms=rev_lat,
                        dep_ready_ms=existing.draft_ready_ms,
                        serialize=self.cfg.serialize_llm_worker,
                    )
                    if rev_ready <= deadline:
                        if is_changed:
                            self.flicker_total += 1
                        ep_rev = self.fence.capture_epoch(ev.unit_id)
                        existing.src_text = ev.text
                        existing.ref_text = ev.ref_text
                        existing.src_end_ms = ev.src_end_ms
                        existing.terms = list(ev.terms)
                        if ep_rev is not None and self.fence.try_update_draft(
                            ev.unit_id,
                            ep_rev,
                            rev_hyp,
                            source="final",
                            covers_final=True,
                            ready_ms=rev_ready,
                        ):
                            if is_changed:
                                self.flicker_suppressed += 1
                        seg_deadlines[ev.unit_id] = self._compute_deadline(existing, min_commit_ms=ev.arrival_ms)
                    else:
                        # Missed window: if an earlier unit still owes a tail/final, hold this unit as speculative
                        if _has_earlier_blocker(ev.unit_id):
                            ep_rev = self.fence.capture_epoch(ev.unit_id)
                            if ep_rev is not None and self.fence.try_update_draft(
                                ev.unit_id, ep_rev, rev_hyp, source="final", covers_final=True, ready_ms=rev_ready
                            ):
                                existing.src_text = ev.text
                                existing.ref_text = ev.ref_text
                                existing.src_end_ms = ev.src_end_ms
                                existing.terms = list(ev.terms)
                            seg_deadlines[ev.unit_id] = self._compute_deadline(existing, min_commit_ms=rev_ready)
                            continue
                        # Otherwise flush earlier units, then RE-CHECK blockers before committing!
                        await flush_earlier_than(ev.unit_id, deadline)
                        if _has_earlier_blocker(ev.unit_id):
                            ep_rev = self.fence.capture_epoch(ev.unit_id)
                            if ep_rev is not None and self.fence.try_update_draft(
                                ev.unit_id, ep_rev, rev_hyp, source="final", covers_final=True, ready_ms=rev_ready
                            ):
                                existing.src_text = ev.text
                                existing.ref_text = ev.ref_text
                                existing.src_end_ms = ev.src_end_ms
                                existing.terms = list(ev.terms)
                            seg_deadlines[ev.unit_id] = self._compute_deadline(existing, min_commit_ms=rev_ready)
                            continue
                        await commit_unit(ev.unit_id, deadline)
                        record_partial_leak_stats(ev.unit_id, ev.text, ev.arrival_ms)
                        info = self._committed_partial_info.get(ev.unit_id)
                        if info is not None and has_incomplete_numeric_boundary(info[0], ev.text):
                            tail_src = ev.text
                        else:
                            tail_src = self.coverage.missing_tail_for(ev.unit_id, ev.text)
                        if tail_src:
                            await emit_tail(ev, tail_src, min_ready_ms=rev_ready)
                        else:
                            self.coverage.record_commit(ev.unit_id, ev.text, "", is_final=True, is_tail=False)
                            if ev.unit_id in unresolved_tails:
                                unresolved_tails.remove(ev.unit_id)
                        refresh_deadlines(ev.arrival_ms)
                        continue

                # Case 3: No partial existed -> draft directly from final
                else:
                    if self.cfg.use_adaptive_bp:
                        should_comp = self.bp.current_action().should_compress
                    elif self.cfg.fixed_compress_thresh_ms is not None:
                        should_comp = self._backlog_ms(ev.arrival_ms) >= self.cfg.fixed_compress_thresh_ms
                    else:
                        should_comp = False
                    mode = "concise" if should_comp else "faithful"
                    hyp, lat = self.translate_fn(ev.text, mode, ev.terms)
                    _, ready_ms = self.deps.schedule(
                        "llm_fast",
                        input_ready_ms=ev.arrival_ms,
                        latency_ms=lat,
                        serialize=self.cfg.serialize_llm_worker,
                    )
                    seg = PendingSegment(
                        segment_id=ev.unit_id,
                        src_text=ev.text,
                        ref_text=ev.ref_text,
                        src_start_ms=ev.src_start_ms,
                        src_end_ms=ev.src_end_ms,
                        created_ms=ev.arrival_ms,
                        terms=list(ev.terms),
                        compressed=(mode == "concise"),
                    )
                    self.fence.register(seg)
                    ep = self.fence.capture_epoch(ev.unit_id)
                    assert ep is not None
                    self.fence.try_update_draft(
                        ev.unit_id, ep, hyp, source="final", covers_final=True, ready_ms=ready_ms
                    )
                    active_segs[ev.unit_id] = seg
                    pending_order.append(ev.unit_id)
                    pending_order.sort(key=lambda u: unit_order_map[u])
                    seg_deadlines[ev.unit_id] = self._compute_deadline(seg, min_commit_ms=ev.arrival_ms)

                seg_cur = active_segs.get(ev.unit_id)
                if seg_cur is not None:
                    spawn_sidecar_if_eligible(seg_cur, ev)
                    if not self.cfg.use_jit_shadow and not _has_earlier_blocker(ev.unit_id):
                        await flush_earlier_than(ev.unit_id, seg_deadlines[ev.unit_id])
                        if not _has_earlier_blocker(ev.unit_id):
                            await commit_unit(ev.unit_id, seg_deadlines[ev.unit_id])
                            refresh_deadlines(self.last_commit_ms)

        # Flush remaining open units strictly in online order; never backdate blocked units before EOF
        while pending_order:
            head_uid = pending_order[0]
            due_ms = max(seg_deadlines[head_uid], max_seen_arrival_ms)
            await commit_unit(head_uid, due_ms)
            refresh_deadlines(due_ms)

        # Post-hoc physical source-order accounting (separated cleanly from online arrival scheduling!)
        phys_order_map = {
            uid: i
            for i, (uid, _) in enumerate(
                sorted(observed_unit_meta.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]))
            )
        }
        phys_order_violations = 0
        max_phys_ord = -1
        for pev in self.events:
            ord_i = phys_order_map.get(pev.unit_id)
            if ord_i is None:
                continue
            if ord_i < max_phys_ord:
                phys_order_violations += 1
            else:
                max_phys_ord = ord_i

        return SessionMetrics(
            label=self.cfg.label,
            events=self.events,
            summary=self._summarize(expected_final_ids, eval_ref_map, phys_order_violations=phys_order_violations),
            trace=self.trace,
        )

    def _summarize(
        self,
        expected_unit_ids: Optional[Iterable[str]] = None,
        eval_ref_map: Optional[Dict[str, str]] = None,
        *,
        phys_order_violations: Optional[int] = None,
    ) -> Dict:
        return summarize_play_events(
            self.events,
            coverage=self.coverage,
            causal_violations=self.deps.causal_violations,
            expected_unit_ids=expected_unit_ids,
            eval_ref_map=eval_ref_map,
            extra={
                "source_order_violations": (
                    phys_order_violations if phys_order_violations is not None else self.deps.source_order_violations
                ),
                "flicker_total": self.flicker_total,
                "flicker_suppressed": self.flicker_suppressed,
                "flicker_leaks": self.flicker_leaks,
                "partial_commit_revisions": self.flicker_leaks,
                "corrupted_partial_leaks": self.corrupted_partial_leaks,
                "corrupted_audible_before_final": self.corrupted_audible_before_final,
                "flicker_leak_rate": round(self.flicker_leaks / max(1, self.flicker_total), 4) if self.flicker_total else 0.0,
                "compressed_count": self.compressed_count,
                "shadow_hidden_compresses": self.shadow_hidden_compresses,
                "guardrail_triggers": self.guardrail_triggers,
                "guardrail_fallback_incomplete": self.guardrail_fallback_incomplete,
                "guardrail_unresolved": self.guardrail_unresolved,
                "sidecar_calls": self.sidecar_calls,
                "sidecar_wins": self.fence.sidecar_wins,
                "sidecar_text_changed": self.fence.sidecar_text_changed,
                "sidecar_timeouts": self.fence.sidecar_timeouts,
                "sidecar_rejected_verbose": self.fence.sidecar_rejected_verbose,
                "sidecar_rejected_guardrail": self.fence.sidecar_rejected_guardrail,
                "stale_writes_dropped": self.fence.stale_writes_dropped,
                "bp_level_transitions": self.bp.level_transitions,
            },
        )


def summarize_play_events(
    events: List[PlayEvent],
    *,
    coverage: CoverageLedger,
    causal_violations: int,
    expected_unit_ids: Optional[Iterable[str]] = None,
    eval_ref_map: Optional[Dict[str, str]] = None,
    extra: Optional[Dict] = None,
) -> Dict:
    if not events:
        return {}
    grouped: Dict[str, List[PlayEvent]] = {}
    for ev in events:
        grouped.setdefault(ev.unit_id, []).append(ev)

    end_offs = []
    start_offs = []
    xs = []
    hyp_list, ref_list = [], []
    sd = {"1.00x": 0, "1.10x": 0, "1.15x": 0}
    for uid, evs in grouped.items():
        first_ev = min(evs, key=lambda e: e.play_start_ms)
        last_ev = max(evs, key=lambda e: e.play_end_ms)
        end_offs.append((last_ev.play_end_ms - last_ev.src_end_ms) / 1000.0)
        start_offs.append((first_ev.play_start_ms - first_ev.src_start_ms) / 1000.0)
        xs.append(last_ev.src_end_ms / 60000.0)
        full_hyp = " ".join(e.hyp_text.strip() for e in sorted(evs, key=lambda e: e.play_start_ms) if e.hyp_text.strip())
        ref = (eval_ref_map or {}).get(uid) or next((e.ref_text.strip() for e in reversed(evs) if e.ref_text.strip()), "")
        if ref:
            hyp_list.append(full_hyp)
            ref_list.append(ref)
        sp = last_ev.speed_ratio
        if sp >= 1.14:
            sd["1.15x"] += 1
        elif sp >= 1.05:
            sd["1.10x"] += 1
        else:
            sd["1.00x"] += 1

    se = sorted(end_offs)
    xm = sum(xs) / len(xs)
    ym = sum(end_offs) / len(end_offs)
    den = sum((x - xm) ** 2 for x in xs)
    slope = (sum((x - xm) * (y - ym) for x, y in zip(xs, end_offs)) / den) if den > 1e-9 else 0.0

    total_excess_s = sum(e.excess_pause_ms for e in events) / 1000.0
    total_chars = sum(len(re.sub(r"\s+", "", e.hyp_text or "")) for e in events)
    stalls = sum(1 for e in events if e.is_stall)
    if ref_list:
        import sacrebleu

        bleu = sacrebleu.corpus_bleu(hyp_list, [ref_list]).score
        chrf = sacrebleu.corpus_chrf(hyp_list, [ref_list]).score
    else:
        bleu = 0.0
        chrf = 0.0

    cov = coverage.summary(len(grouped), expected_unit_ids=expected_unit_ids)
    out = {
        "num_units": len(grouped),
        "num_clips": len(events),
        "first_audio_s": round(start_offs[0], 2),
        "mean_end_offset_s": round(sum(end_offs) / len(end_offs), 2),
        "p95_end_offset_s": round(se[min(len(se) - 1, int(0.95 * len(se)))], 2),
        "final_end_offset_s": round(end_offs[-1], 2),
        "drift_slope_s_per_min": round(slope, 2),
        "gap_s_per_100_chars": round((total_excess_s / max(1, total_chars)) * 100.0, 3),
        "stall_count": stalls,
        "stall_rate": round(stalls / max(1, len(events)), 3),
        "bleu": round(bleu, 2),
        "chrf": round(chrf, 2),
        "normal_speed_ratio": round(sd["1.00x"] / max(1, len(grouped)), 4),
        "speed_dist": sd,
        "unit_coverage_ratio": cov["unit_coverage_ratio"],
        "tail_compensations_emitted": cov["tail_compensations_emitted"],
        "causal_violations": causal_violations,
    }
    if extra:
        out.update(extra)
    return out
