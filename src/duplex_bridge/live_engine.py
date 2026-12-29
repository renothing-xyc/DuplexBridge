"""Genuine concurrent asyncio live engine for DuplexBridge.

Fixes:
  - Commit & fence BEFORE awaiting cancelled sidecar cleanup so a cleanup-resistant
    sidecar cannot delay playout past `commit_budget_s` (GPT P0-3).
  - Authoritative ASR revisions beat speculative sidecars via `EpochFence` priority.
  - Compensation verification checks BOTH non-silent emitted audio AND preserved
    qualifier/constraint words so an ignoring next-turn output like "Sure!" returns
    `compensation_played = False` (GPT P0-5).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, List, Optional, Set

import numpy as np

from .primitives import (
    FactGuardrail,
    _CRITICAL_MODIFIER_EN_RE,
    _normalize_text,
    classify_interrupt,
    extract_pinned_slots,
    word_boundary_at_ms,
)
from .audio_clock import (
    PCMPlayoutClock,
    TARGET_SR,
    _synth_tone_pcm,
    build_compensation_text,
    last_clause_of,
    reconstruct_boundary_constraint,
    verify_compensation_preserved,
)
from .epoch_fence import CancellationToken, EpochFence, PendingSegment, SegmentState


@dataclass
class LiveTurnResult:
    segment_id: str
    committed_text: str
    sidecar_applied: bool
    sidecar_cancelled: bool
    stale_writes_dropped: int
    playout_elapsed_ms: float
    wall_commit_ms: float
    guardrail_status: str = "unchecked"


@dataclass
class LiveBargeInTurnResult:
    action: str
    measured_preemption_ms: float
    heard_prefix: str
    unheard_suffix: str
    missed_modifiers: List[str]
    next_turn_prompt_context: str
    next_turn_output: str
    compensation_played: bool


class LiveAsyncRuntime:
    """Real single-session concurrent asyncio runtime for DuplexBridge."""

    def __init__(self) -> None:
        self.fence = EpochFence()
        self.guard = FactGuardrail()
        self.clock = PCMPlayoutClock()
        self.conversation_history: List[str] = []
        self.pending_constraints: List[str] = []
        self._detached_tasks: Set[asyncio.Task] = set()

    def _track_detached(self, task: asyncio.Task) -> None:
        self._detached_tasks.add(task)
        task.add_done_callback(self._detached_tasks.discard)

    async def aclose(self) -> None:
        """Drain any detached cancelled background tasks cleanly at session shutdown."""
        if not self._detached_tasks:
            return
        tasks = list(self._detached_tasks)
        await asyncio.gather(*tasks, return_exceptions=True)

    async def process_speculative_turn(
        self,
        *,
        segment_id: str,
        src_text: str,
        fast_coro: Callable[[str], Awaitable[str]],
        sidecar_coro: Callable[[str, str], Awaitable[str]],
        revision_coro: Optional[Callable[[str], Awaitable[tuple[str, float]]]] = None,
        commit_budget_s: float = 0.08,
        tts_fn: Optional[Callable[[str], np.ndarray]] = None,
        pace_ratio: float = 0.0,
    ) -> LiveTurnResult:
        """Run fast draft + concurrent slow sidecar (+ optional faster ASR revision) under real wall-clock budget."""
        t0 = time.perf_counter()
        seg = PendingSegment(
            segment_id=segment_id,
            src_text=src_text,
            ref_text="",
            src_start_ms=0.0,
            src_end_ms=0.0,
            created_ms=t0 * 1000.0,
        )
        self.fence.register(seg)
        turn_inc = self.fence.incarnation_of(segment_id)
        ep0 = self.fence.capture_epoch(segment_id, expected_incarnation=turn_inc)
        assert ep0 is not None
        try:
            draft = await fast_coro(src_text)
        except asyncio.CancelledError:
            self.fence.transition(segment_id, SegmentState.TRUNCATED, expected_incarnation=turn_inc)
            raise
        # Abort immediately if this turn's incarnation was superseded while awaiting fast_coro (fixes GPT v4 P0-2!)
        if not self.fence.try_update_draft(segment_id, ep0, draft, source="partial"):
            return LiveTurnResult(
                segment_id=segment_id,
                committed_text="",
                sidecar_applied=False,
                sidecar_cancelled=True,
                stale_writes_dropped=self.fence.stale_writes_dropped,
                playout_elapsed_ms=0.0,
                wall_commit_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        sc_tok = CancellationToken()
        sc_dispatch_ep = self.fence.capture_epoch(segment_id, expected_incarnation=turn_inc)
        if sc_dispatch_ep is None:
            return LiveTurnResult(
                segment_id=segment_id,
                committed_text="",
                sidecar_applied=False,
                sidecar_cancelled=True,
                stale_writes_dropped=self.fence.stale_writes_dropped,
                playout_elapsed_ms=0.0,
                wall_commit_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        pinned_slots = extract_pinned_slots(src_text)
        last_verified_draft: Optional[str] = (
            draft if (draft.strip() and (not pinned_slots or self.guard.check(pinned_slots, draft)[0])) else None
        )
        base_len = len(draft)

        async def run_sidecar() -> bool:
            nonlocal last_verified_draft
            try:
                refined = await sidecar_coro(src_text, draft)
                if not refined or not refined.strip():
                    return False
                if base_len > 0 and len(refined) > int(base_len * 1.15) + 4:
                    self.fence.sidecar_rejected_verbose += 1
                    return False
                if pinned_slots and not self.guard.check(pinned_slots, refined)[0]:
                    self.fence.sidecar_rejected_guardrail += 1
                    return False
                ok = self.fence.try_update_draft(
                    segment_id,
                    sc_dispatch_ep,
                    refined,
                    source="sidecar",
                    is_sidecar=True,
                    token=sc_tok,
                )
                if ok:
                    last_verified_draft = refined
                return ok
            except asyncio.CancelledError:
                return False

        sidecar_task = asyncio.create_task(run_sidecar())

        rev_task: Optional[asyncio.Task] = None
        if revision_coro is not None:
            rev_dispatch_ep = self.fence.capture_epoch(segment_id, expected_incarnation=turn_inc)
            if rev_dispatch_ep is not None:
                async def run_rev() -> bool:
                    nonlocal last_verified_draft
                    try:
                        rev_text, delay_s = await revision_coro(src_text)
                        if delay_s > 0:
                            await asyncio.sleep(delay_s)
                        if not rev_text or not rev_text.strip():
                            return False
                        ok = self.fence.try_update_draft(
                            segment_id,
                            rev_dispatch_ep,
                            rev_text,
                            source="final",
                            covers_final=True,
                        )
                        if ok and (not pinned_slots or self.guard.check(pinned_slots, rev_text)[0]):
                            last_verified_draft = rev_text
                        return ok
                    except asyncio.CancelledError:
                        return False

                rev_task = asyncio.create_task(run_rev())

        def _cancel_children() -> bool:
            cancelled = False
            if not sidecar_task.done():
                sc_tok.cancel()
                sidecar_task.cancel()
                cancelled = True
                self._track_detached(sidecar_task)
            if rev_task is not None and not rev_task.done():
                rev_task.cancel()
                self._track_detached(rev_task)
            return cancelled

        remaining_s = max(0.0, commit_budget_s - (time.perf_counter() - t0))
        try:
            await asyncio.sleep(remaining_s)
        except asyncio.CancelledError:
            _cancel_children()
            self.fence.transition(segment_id, SegmentState.TRUNCATED, expected_incarnation=turn_inc)
            raise

        # Cancel & fence IMMEDIATELY (bound strictly to `turn_inc`!) without awaiting slow cleanup!
        sidecar_cancelled = _cancel_children()

        wall_commit_ms = (time.perf_counter() - t0) * 1000.0
        if not self.fence.transition(segment_id, SegmentState.COMMITTED, now_ms=wall_commit_ms, expected_incarnation=turn_inc):
            return LiveTurnResult(
                segment_id=segment_id,
                committed_text="",
                sidecar_applied=False,
                sidecar_cancelled=sidecar_cancelled,
                stale_writes_dropped=self.fence.stale_writes_dropped,
                playout_elapsed_ms=0.0,
                wall_commit_ms=round(wall_commit_ms, 2),
            )
        committed_text = seg.draft_en
        # Validate the final selected live output (fast, revision, or sidecar) right before playout.
        # If an authoritative revision violates FactGuardrail (or is empty) while a verified
        # draft exists for this fixed `src_text`, protect the listener by restoring it.
        if not committed_text.strip() or (pinned_slots and not self.guard.check(pinned_slots, committed_text)[0]):
            if last_verified_draft is not None:
                committed_text = last_verified_draft
                g_status = "verified"
            else:
                g_status = "unresolved"
        else:
            g_status = "verified"

        tp0 = time.perf_counter()
        pcm = tts_fn(committed_text) if tts_fn else _synth_tone_pcm(0.25)
        try:
            _, play_preempted = await self.clock.play_pcm_realtime(pcm, pace_ratio=pace_ratio)
        except asyncio.CancelledError:
            self.fence.transition(segment_id, SegmentState.TRUNCATED, expected_incarnation=turn_inc)
            raise
        playout_ms = (time.perf_counter() - tp0) * 1000.0
        if play_preempted:
            self.fence.transition(segment_id, SegmentState.TRUNCATED, expected_incarnation=turn_inc)
        else:
            played_ok = self.fence.transition(
                segment_id,
                SegmentState.PLAYED,
                now_ms=time.perf_counter() * 1000.0,
                expected_incarnation=turn_inc,
            )
            if played_ok:
                self.conversation_history.append(committed_text)

        return LiveTurnResult(
            segment_id=segment_id,
            committed_text=committed_text,
            sidecar_applied=seg.sidecar_applied,
            sidecar_cancelled=sidecar_cancelled,
            stale_writes_dropped=self.fence.stale_writes_dropped,
            playout_elapsed_ms=round(playout_ms, 2),
            wall_commit_ms=round(wall_commit_ms, 2),
            guardrail_status=g_status,
        )

    async def process_barge_in_and_next_turn(
        self,
        *,
        active_en_text: str,
        active_pcm: np.ndarray,
        listener_utterance: str,
        next_turn_fn: Callable[[str, str], Awaitable[str]],
        interrupt_at_ratio: float = 0.42,
        pace_ratio: float = 0.05,
        tts_fn: Optional[Callable[[str], np.ndarray]] = None,
    ) -> LiveBargeInTurnResult:
        """Stop live PCM on true barge-in, inject unheard qualifier, and verify compensation playback."""
        decision = classify_interrupt(listener_utterance)
        my_gen = self.clock.alloc_play_gen()
        total_ms = (active_pcm.size / TARGET_SR) * 1000.0

        async def driver() -> None:
            target = max(self.clock.frame_samples, int(active_pcm.size * interrupt_at_ratio))
            while self.clock.played_frames_for(my_gen) < target and not self.clock.is_stopped(my_gen):
                await asyncio.sleep(0.0005)
            if decision == "DUCK":
                self.clock.duck(0.25)
                await asyncio.sleep(max(0.004, 0.08 * max(0.05, pace_ratio)))
                self.clock.restore_gain()
            elif decision == "PREEMPT":
                self.clock.trigger_interrupt(target_gen=my_gen)

        play_t = asyncio.create_task(self.clock.play_pcm_realtime(active_pcm, pace_ratio=pace_ratio, play_gen=my_gen))
        drv_t = asyncio.create_task(driver())
        played_frames, _ = await play_t
        await drv_t

        played_ms = (played_frames / TARGET_SR) * 1000.0
        if decision != "PREEMPT":
            return LiveBargeInTurnResult(
                action=decision,
                measured_preemption_ms=0.0,
                heard_prefix=active_en_text,
                unheard_suffix="",
                missed_modifiers=[],
                next_turn_prompt_context="",
                next_turn_output="",
                compensation_played=False,
            )

        heard, unheard, _, _ = word_boundary_at_ms(active_en_text, played_ms, total_ms)
        heard_norm = _normalize_text(heard)
        unheard_norm = _normalize_text(unheard)
        boundary = (last_clause_of(heard_norm) + " " + unheard_norm).strip() if (heard_norm and not heard_norm.rstrip().endswith((".", "!", "?", ";"))) else unheard_norm
        missed = sorted(set(m.group(0).lower() for m in _CRITICAL_MODIFIER_EN_RE.finditer(boundary)))
        constraint = reconstruct_boundary_constraint(unheard_norm, missed, heard_norm) if (missed and unheard_norm.strip()) else ""
        comp_text = build_compensation_text(unheard_norm, missed, heard_norm) if constraint else ""
        ctx_tag = f"[UNHEARD_CONSTRAINT]: {constraint}" if comp_text else ""
        if ctx_tag:
            self.pending_constraints.append(ctx_tag)

        self.conversation_history.append(heard)

        next_out = await next_turn_fn(listener_utterance, ctx_tag)
        comp_pcm = tts_fn(next_out) if tts_fn else _synth_tone_pcm(0.30)
        comp_clock = PCMPlayoutClock()
        cf, _ = await comp_clock.play_pcm_realtime(comp_pcm, pace_ratio=0.0)
        self.conversation_history.append(next_out)

        preserved = verify_compensation_preserved(next_out, missed, constraint)
        comp_played = bool(comp_text) and cf > 0 and comp_clock.emitted_rms() > 1e-4 and preserved

        return LiveBargeInTurnResult(
            action="PREEMPT",
            measured_preemption_ms=round(self.clock.measured_preemption_ms(play_gen=my_gen), 3),
            heard_prefix=heard,
            unheard_suffix=unheard,
            missed_modifiers=missed,
            next_turn_prompt_context=ctx_tag,
            next_turn_output=next_out,
            compensation_played=comp_played,
        )
