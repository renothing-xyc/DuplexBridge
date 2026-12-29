"""Drop-in Pipecat 1.19 scheduling & consistency plugin (`DuplexBridgeFrameProcessor` + `PlayoutClockTap`).

Plug directly into any `pipecat-ai 1.19` pipeline without replacing STT, TTS, VAD, or WebRTC:

    from duplex_bridge.pipecat_adapter import DuplexBridgeFrameProcessor, PlayoutClockTap

    duplex = DuplexBridgeFrameProcessor(translator=my_translate, wait_for_final=True)
    tap = PlayoutClockTap(duplex)
    pipeline = Pipeline([stt, duplex, tts, tap, transport.output()])

Capabilities:
  - Automatic downstream playout backlog probing via `PlayoutClockTap` (no manual `backlog_fn` required).
  - Debounced JIT shadow-window interim commits + committed-prefix/tail reconciliation per `user_id`.
  - Compress-first hysteresis backpressure (`1.00x` -> `1.00x + concise` -> `1.15x + concise`) emitting `TTSUpdateSettingsFrame`.
  - Non-blocking `asyncio.create_task()` background sidecar fenced by `EpochFence` + `CancellationToken`.
  - O(1) lightweight lexical/slot `FactGuardrail` fast check (not a complete NLI prover).
  - Full-duplex backchannel gating (`DUCK` without false interrupt) and hard barge-in unheard-constraint
    compensation (`[UNHEARD_CONSTRAINT]`) using real audio frame consumption positions.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections import deque
from typing import Awaitable, Callable, Deque, Dict, List, Optional, Set, Tuple, Union

from pipecat.frames.frames import (
    AudioRawFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    TextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSUpdateSettingsFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from .audio_clock import (
    build_compensation_text,
    last_clause_of,
    reconstruct_boundary_constraint,
    verify_compensation_preserved,
)
from .epoch_fence import CancellationToken, EpochFence, PendingSegment, SegmentState
from .primitives import (
    BackpressureAction,
    BackpressureController,
    FactGuardrail,
    _CRITICAL_MODIFIER_EN_RE,
    _normalize_text,
    classify_interrupt,
    estimate_tts_duration_ms,
    extract_pinned_slots,
    has_incomplete_numeric_boundary,
    word_boundary_at_ms,
)


def _audio_frame_duration_ms(frame: AudioRawFrame) -> float:
    """Compute duration in ms for a 16-bit PCM Pipecat audio frame."""
    audio = getattr(frame, "audio", b"") or b""
    sr = max(1, int(getattr(frame, "sample_rate", 24000) or 24000))
    ch = max(1, int(getattr(frame, "num_channels", 1) or 1))
    samples = len(audio) / (2.0 * ch)
    return (samples / sr) * 1000.0


class PlayoutClockTap(FrameProcessor):
    """Lightweight downstream tap tracking real Pipecat audio frame consumption & backlog."""

    def __init__(
        self,
        processor: Optional["DuplexBridgeFrameProcessor"] = None,
        *,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        super().__init__()
        self._processor = processor
        self._clock_fn = clock_fn or (lambda: time.monotonic() * 1000.0)
        self.cursor_end_ms: float = 0.0
        self._turn_start_ms: float = 0.0
        self._turn_total_ms: float = 0.0
        self._in_tts_turn: bool = False
        self.total_audio_ms: float = 0.0
        self.frames_seen: int = 0
        self.interruptions_seen: int = 0
        if processor is not None:
            processor.attach_playout_tap(self)

    def _now_ms(self) -> float:
        return float(self._clock_fn())

    def backlog_ms(self) -> float:
        return max(0.0, self.cursor_end_ms - self._now_ms())

    def is_playing(self) -> bool:
        return self._in_tts_turn or self.backlog_ms() > 0.0

    def playback_position_ms(self) -> Tuple[float, float]:
        """Return `(played_ms, total_ms)` for the current or most recent spoken turn."""
        if self._turn_total_ms <= 0.0:
            return 0.0, 0.0
        remaining = self.backlog_ms()
        played = max(0.0, min(self._turn_total_ms, self._turn_total_ms - remaining))
        return played, self._turn_total_ms

    def reset_for_new_turn(self, est_total_ms: float = 0.0) -> None:
        self._turn_start_ms = self._now_ms()
        self._turn_total_ms = max(0.0, est_total_ms)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        now = self._now_ms()

        if isinstance(frame, TTSStartedFrame):
            self._in_tts_turn = True
            self._turn_start_ms = now
            self._turn_total_ms = 0.0
        elif isinstance(frame, (TTSAudioRawFrame, OutputAudioRawFrame, AudioRawFrame)):
            dur_ms = _audio_frame_duration_ms(frame)
            if dur_ms > 0.0:
                if self.cursor_end_ms < now:
                    self._turn_start_ms = now
                    self.cursor_end_ms = now
                self.cursor_end_ms += dur_ms
                self._turn_total_ms += dur_ms
                self.total_audio_ms += dur_ms
                self.frames_seen += 1
        elif isinstance(frame, TTSStoppedFrame):
            self._in_tts_turn = False
        elif isinstance(frame, InterruptionFrame):
            self.interruptions_seen += 1
            played_ms, total_ms = self.playback_position_ms()
            self._in_tts_turn = False
            self.cursor_end_ms = now
            self._turn_total_ms = 0.0
            if self._processor is not None:
                self._processor.notify_playout_interrupted(played_ms=played_ms, total_ms=total_ms)

        await self.push_frame(frame, direction)


class DuplexBridgeFrameProcessor(FrameProcessor):
    """Drop-in Pipecat 1.19 FrameProcessor adding SI scheduling, EpochFence, FactGuardrail & barge-in compensation."""

    def __init__(
        self,
        *,
        translator: Callable[[str, bool], Union[str, Awaitable[str]]],
        sidecar_fn: Optional[Callable[[str, str], Awaitable[str]]] = None,
        backlog_fn: Optional[Callable[[], float]] = None,
        playout_tap: Optional[PlayoutClockTap] = None,
        on_backpressure_action: Optional[Callable[[BackpressureAction], None]] = None,
        on_duck_action: Optional[Callable[[float], None]] = None,
        terms_fn: Optional[Callable[[str], List[str]]] = None,
        bilingual_terms: Optional[Dict[str, List[str]]] = None,
        jit_hold_ms: float = 450.0,
        sidecar_timeout_ms: Optional[float] = 80.0,
        wait_for_final: bool = False,
        emit_tts_settings: bool = True,
        enable_bargein_gating: bool = False,
        clock_fn: Optional[Callable[[], float]] = None,
        l1_enter_ms: float = 1100.0,
        l2_enter_ms: float = 4500.0,
        hysteresis_ms: float = 450.0,
    ) -> None:
        super().__init__()
        self._translator = translator
        self._sidecar_fn = sidecar_fn
        self._backlog_fn = backlog_fn
        self._playout_tap: Optional[PlayoutClockTap] = None
        self._on_bp_action = on_backpressure_action
        self._on_duck_action = on_duck_action
        self._terms_fn = terms_fn or (lambda _: [])
        self._bilingual_terms = bilingual_terms or {}
        self._jit_hold_ms = jit_hold_ms
        self._sidecar_timeout_ms = sidecar_timeout_ms
        self._wait_for_final = wait_for_final
        self._emit_tts_settings = emit_tts_settings
        self._enable_bargein_gating = enable_bargein_gating
        self._clock_fn = clock_fn or (lambda: time.monotonic() * 1000.0)

        self.bp = BackpressureController(
            l1_enter_ms=l1_enter_ms,
            l2_enter_ms=l2_enter_ms,
            hysteresis_ms=hysteresis_ms,
        )
        self.guard = FactGuardrail()
        self.fence = EpochFence()
        self._active_seg: Optional[PendingSegment] = None
        self._active_user_id: str = ""
        self._committed_prefix_by_user: Dict[str, str] = {}
        self._committed_hyp_by_user: Dict[str, str] = {}
        self._finalized_src_by_user: Dict[str, str] = {}
        self._pending_jit_task: Optional[asyncio.Task] = None
        self._pending_sidecar_task: Optional[asyncio.Task] = None
        self._pending_sidecar_tok: Optional[CancellationToken] = None
        self._detached_tasks: Set[asyncio.Task] = set()
        self._backlog_hist: Deque[Tuple[float, float]] = deque(maxlen=32)
        self._seq: int = 0

        # Active playout tracking for Feature 3 (backchannel gating + unheard-constraint compensation)
        self._active_spoken_text: str = ""
        self._active_spoken_start_ms: float = 0.0
        self._active_spoken_total_ms: float = 0.0
        self.pending_constraints: Deque[str] = deque()

        # Telemetry counters
        self.guardrail_fallbacks: int = 0
        self.guardrail_unresolved: int = 0
        self.sidecar_rejected_guardrail: int = 0
        self.sidecar_rejected_verbose: int = 0
        self.translator_calls: int = 0
        self.superseded_interims_skipped: int = 0
        self.duplicates_suppressed: int = 0
        self.tails_emitted: int = 0
        self.corrections_emitted: int = 0
        self.sidecar_applied_count: int = 0
        self.sidecar_timeouts: int = 0
        self.backchannels_ducked: int = 0
        self.hard_interrupts_preempted: int = 0
        self.compensations_injected: int = 0

        if playout_tap is not None:
            self.attach_playout_tap(playout_tap)

    def attach_playout_tap(self, tap: PlayoutClockTap) -> None:
        """Bind a downstream `PlayoutClockTap` for automatic backlog & playout-cursor feedback."""
        self._playout_tap = tap
        tap._processor = self

    def _now_ms(self) -> float:
        return float(self._clock_fn())

    def _track(self, task: asyncio.Task) -> None:
        self._detached_tasks.add(task)
        task.add_done_callback(self._detached_tasks.discard)

    def _compute_backlog(self) -> Tuple[float, float]:
        now_ms = self._now_ms()
        if self._backlog_fn is not None:
            b_ms = max(0.0, float(self._backlog_fn()))
        elif self._playout_tap is not None:
            b_ms = self._playout_tap.backlog_ms()
        else:
            b_ms = 0.0
        self._backlog_hist.append((now_ms, b_ms))
        if len(self._backlog_hist) >= 2:
            t0, b0 = self._backlog_hist[0]
            dt_ms = now_ms - t0
            rate = (b_ms - b0) / dt_ms if dt_ms >= 50.0 else 0.0
        else:
            rate = 0.0
        return b_ms, rate

    def _is_playout_active(self) -> bool:
        if self._playout_tap is not None and self._playout_tap.is_playing():
            return True
        if self._active_spoken_text and self._active_spoken_total_ms > 0.0:
            elapsed = self._now_ms() - self._active_spoken_start_ms
            if 0.0 <= elapsed < self._active_spoken_total_ms:
                return True
        return False

    def _current_playout_position(self) -> Tuple[float, float]:
        if self._playout_tap is not None:
            tp_played, tp_total = self._playout_tap.playback_position_ms()
            if tp_total > 0.0:
                return tp_played, tp_total
        if self._active_spoken_total_ms > 0.0:
            elapsed = max(0.0, self._now_ms() - self._active_spoken_start_ms)
            return min(self._active_spoken_total_ms, elapsed), self._active_spoken_total_ms
        return 0.0, 0.0

    def notify_playout_interrupted(
        self,
        *,
        played_ms: Optional[float] = None,
        total_ms: Optional[float] = None,
    ) -> Optional[str]:
        """Extract and queue any unheard critical modifier/constraint at the interruption cursor."""
        spoken = self._active_spoken_text
        if not spoken:
            return None
        cur_played, cur_total = self._current_playout_position()
        p_ms = cur_played if played_ms is None else max(0.0, float(played_ms))
        t_ms = cur_total if total_ms is None or total_ms <= 0.0 else float(total_ms)
        if t_ms <= 0.0:
            t_ms = estimate_tts_duration_ms(spoken, speed_ratio=1.0)
        heard, unheard, _, _ = word_boundary_at_ms(spoken, p_ms, t_ms)
        heard_norm = _normalize_text(heard)
        unheard_norm = _normalize_text(unheard)
        if not unheard_norm.strip():
            self._active_spoken_text = ""
            return None
        boundary = (
            f"{last_clause_of(heard_norm)} {unheard_norm}".strip()
            if (heard_norm and not heard_norm.rstrip().endswith((".", "!", "?", ";")))
            else unheard_norm
        )
        missed = sorted(set(m.group(0).lower() for m in _CRITICAL_MODIFIER_EN_RE.finditer(boundary)))
        constraint = reconstruct_boundary_constraint(unheard_norm, missed, heard_norm) if missed else ""
        self._active_spoken_text = ""
        self._active_spoken_total_ms = 0.0
        if constraint:
            tag = f"[UNHEARD_CONSTRAINT]: {constraint}"
            self.pending_constraints.append(tag)
            return tag
        return None

    def handle_listener_utterance(
        self,
        text: str,
        *,
        played_ms: Optional[float] = None,
        total_ms: Optional[float] = None,
    ) -> str:
        """Classify listener barge-in utterance as `DUCK`, `PREEMPT`, or `IGNORE`."""
        decision = classify_interrupt(text)
        if decision == "DUCK":
            self.backchannels_ducked += 1
            if self._on_duck_action is not None:
                self._on_duck_action(0.25)
            return "DUCK"
        if decision == "PREEMPT":
            self.hard_interrupts_preempted += 1
            self.notify_playout_interrupted(played_ms=played_ms, total_ms=total_ms)
            return "PREEMPT"
        return "IGNORE"

    def _cancel_jit(self) -> None:
        if self._pending_jit_task is not None and not self._pending_jit_task.done():
            self._pending_jit_task.cancel()
            self._track(self._pending_jit_task)
        self._pending_jit_task = None

    def _cancel_sidecar(self) -> None:
        if self._pending_sidecar_tok is not None:
            self._pending_sidecar_tok.cancel()
        if self._pending_sidecar_task is not None and not self._pending_sidecar_task.done():
            self._pending_sidecar_task.cancel()
            self._track(self._pending_sidecar_task)
        self._pending_sidecar_task = None
        self._pending_sidecar_tok = None

    def _slots_for(self, src_text: str):
        return extract_pinned_slots(
            src_text,
            self._terms_fn(src_text),
            bilingual_terms=self._bilingual_terms,
        )

    async def _call_translator(self, src_text: str, concise: bool) -> str:
        res = self._translator(src_text, concise)
        if inspect.isawaitable(res):
            res = await res
        return str(res)

    async def _translate_guarded(self, src_text: str, action: BackpressureAction) -> str:
        self.translator_calls += 1
        out_text = await self._call_translator(src_text, action.should_compress)
        slots = self._slots_for(src_text)
        if self.guard.check(slots, out_text)[0]:
            return out_text
        if action.should_compress:
            self.translator_calls += 1
            fb = await self._call_translator(src_text, False)
            self.guardrail_fallbacks += 1
            if not self.guard.check(slots, fb)[0]:
                self.guardrail_unresolved += 1
            return fb
        self.guardrail_unresolved += 1
        return out_text

    def _apply_pending_compensation(self, out_text: str) -> str:
        """Ensure any queued unheard constraint from a prior hard barge-in is spoken next."""
        if not self.pending_constraints:
            return out_text
        tag = self.pending_constraints.popleft()
        raw_constraint = tag.replace("[UNHEARD_CONSTRAINT]:", "", 1).strip()
        if not raw_constraint:
            return out_text
        if not verify_compensation_preserved(out_text, [], raw_constraint):
            comp = build_compensation_text(raw_constraint, [])
            if comp:
                self.compensations_injected += 1
                return f"{comp} {out_text}".strip() if out_text.strip() else comp
        else:
            self.compensations_injected += 1
        return out_text

    async def _emit_committed(
        self,
        seg: PendingSegment,
        out_text: str,
        action: BackpressureAction,
        direction: FrameDirection,
        *,
        committed_partial_user_id: Optional[str] = None,
        committed_partial_src: str = "",
        is_final: bool = False,
    ) -> None:
        if is_final and self.pending_constraints:
            out_text = self._apply_pending_compensation(out_text)
        if self._on_bp_action is not None:
            self._on_bp_action(action)
        if self._emit_tts_settings:
            await self.push_frame(
                TTSUpdateSettingsFrame(
                    settings={
                        "speed": action.speed_ratio,
                        "silence_gap_ms": action.silence_gap_ms,
                        "bp_level": action.level,
                    }
                ),
                direction,
            )
        if committed_partial_user_id is not None:
            prev_prefix = self._committed_prefix_by_user.get(committed_partial_user_id, "").strip()
            prev_hyp = self._committed_hyp_by_user.get(committed_partial_user_id, "").strip()
            cur_src = (committed_partial_src or "").strip()
            if prev_prefix and prev_hyp and cur_src.startswith(prev_prefix) and cur_src != prev_prefix:
                assembled_hyp = f"{prev_hyp} {out_text}".strip()
                full_slots = self._slots_for(cur_src)
                if full_slots and not self.guard.check(full_slots, assembled_hyp)[0]:
                    self.guardrail_unresolved += 1
                self._committed_hyp_by_user[committed_partial_user_id] = assembled_hyp
            else:
                self._committed_hyp_by_user[committed_partial_user_id] = out_text
            self._committed_prefix_by_user[committed_partial_user_id] = cur_src

        if out_text.strip():
            self._active_spoken_text = out_text
            self._active_spoken_start_ms = self._now_ms()
            self._active_spoken_total_ms = estimate_tts_duration_ms(out_text, action.speed_ratio)

        self.fence.transition(seg.segment_id, SegmentState.COMMITTED)
        self.fence.transition(seg.segment_id, SegmentState.PLAYED)
        await self.push_frame(TextFrame(text=out_text), direction)

    def _maybe_spawn_sidecar(self, seg: PendingSegment, src_text: str) -> None:
        if self._sidecar_fn is None:
            return
        self._cancel_sidecar()
        disp_ep = self.fence.capture_epoch(seg.segment_id)
        if disp_ep is None:
            return
        tok = CancellationToken()
        self._pending_sidecar_tok = tok
        slots = self._slots_for(src_text)
        base_len = len(seg.draft_en)

        async def run_sc() -> None:
            try:
                refined = await self._sidecar_fn(src_text, seg.draft_en)
                if not refined or not refined.strip():
                    return
                if base_len > 0 and len(refined) > int(base_len * 1.15) + 4:
                    self.sidecar_rejected_verbose += 1
                    return
                if slots and not self.guard.check(slots, refined)[0]:
                    self.sidecar_rejected_guardrail += 1
                    return
                if self.fence.try_update_draft(
                    seg.segment_id, disp_ep, refined, source="sidecar", is_sidecar=True, token=tok
                ):
                    self.sidecar_applied_count += 1
            except asyncio.CancelledError:
                return

        self._pending_sidecar_task = asyncio.create_task(run_sc())

    async def _jit_commit_after_hold(
        self,
        seg_id: str,
        expected_ep: int,
        user_id: str,
        src_for_jit: str,
        full_src: str,
        direction: FrameDirection,
    ) -> None:
        hold_s = max(0.0, self._jit_hold_ms / 1000.0)
        seg = self._active_seg
        if seg is None or seg.segment_id != seg_id or seg.state != SegmentState.SPECULATIVE:
            return
        if self._sidecar_fn is not None and hold_s >= 0.04:
            try:
                await asyncio.sleep(hold_s * 0.4)
            except asyncio.CancelledError:
                return
            if self._active_seg is not seg or seg.state != SegmentState.SPECULATIVE:
                return
            b_ms, b_rate = self._compute_backlog()
            action = self.bp.decide(b_ms, b_rate)
            draft = await self._translate_guarded(src_for_jit, action)
            if not self.fence.try_update_draft(seg_id, expected_ep, draft, source="partial", covers_final=False):
                return
            self._maybe_spawn_sidecar(seg, src_for_jit)
            sc_wait_s = (
                max(0.0, self._sidecar_timeout_ms / 1000.0)
                if self._sidecar_timeout_ms is not None
                else hold_s * 0.6
            )
            try:
                if self._pending_sidecar_task is not None and sc_wait_s > 0.0:
                    await asyncio.wait({self._pending_sidecar_task}, timeout=sc_wait_s)
                elif sc_wait_s > 0.0:
                    await asyncio.sleep(sc_wait_s)
            except asyncio.CancelledError:
                self._cancel_sidecar()
                return
            if self._active_seg is not seg or seg.state != SegmentState.SPECULATIVE:
                self._cancel_sidecar()
                return
            if self._pending_sidecar_task is not None and not self._pending_sidecar_task.done():
                self.sidecar_timeouts += 1
            self._cancel_sidecar()
            self._active_seg = None
            await self._emit_committed(
                seg,
                seg.draft_en,
                action,
                direction,
                committed_partial_user_id=user_id,
                committed_partial_src=full_src,
            )
            return

        try:
            await asyncio.sleep(hold_s)
        except asyncio.CancelledError:
            return
        seg = self._active_seg
        if seg is None or seg.segment_id != seg_id or seg.state != SegmentState.SPECULATIVE:
            return
        b_ms, b_rate = self._compute_backlog()
        action = self.bp.decide(b_ms, b_rate)
        draft = await self._translate_guarded(src_for_jit, action)
        if not self.fence.try_update_draft(seg_id, expected_ep, draft, source="partial", covers_final=False):
            return
        self._cancel_sidecar()
        self._active_seg = None
        await self._emit_committed(
            seg,
            seg.draft_en,
            action,
            direction,
            committed_partial_user_id=user_id,
            committed_partial_src=full_src,
        )

    def _discard_active(self) -> None:
        if self._active_seg is not None:
            self.fence.transition(self._active_seg.segment_id, SegmentState.TRUNCATED)
            self._active_seg = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, UserStartedSpeakingFrame):
            self._cancel_jit()
            self._cancel_sidecar()
            self._discard_active()
            f_uid = getattr(frame, "user_id", "") or ""
            if f_uid:
                self._committed_prefix_by_user.pop(f_uid, None)
                self._committed_hyp_by_user.pop(f_uid, None)
                self._finalized_src_by_user.pop(f_uid, None)
            elif self._active_user_id:
                self._committed_prefix_by_user.pop(self._active_user_id, None)
                self._committed_hyp_by_user.pop(self._active_user_id, None)
                self._finalized_src_by_user.pop(self._active_user_id, None)
            else:
                self._committed_prefix_by_user.clear()
                self._committed_hyp_by_user.clear()
                self._finalized_src_by_user.clear()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InterruptionFrame):
            self._cancel_jit()
            self._cancel_sidecar()
            if self._active_spoken_text:
                self.notify_playout_interrupted()
            if self._active_user_id:
                self._committed_prefix_by_user.pop(self._active_user_id, None)
                self._committed_hyp_by_user.pop(self._active_user_id, None)
                self._finalized_src_by_user.pop(self._active_user_id, None)
            self._discard_active()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, EndFrame):
            self._cancel_jit()
            self._cancel_sidecar()
            self._discard_active()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InterimTranscriptionFrame):
            if self._enable_bargein_gating and self._is_playout_active():
                if classify_interrupt(frame.text or "") == "DUCK":
                    self.backchannels_ducked += 1
                    if self._on_duck_action is not None:
                        self._on_duck_action(0.25)
                    if self._emit_tts_settings:
                        await self.push_frame(
                            TTSUpdateSettingsFrame(settings={"gain": 0.25, "action": "DUCK"}),
                            direction,
                        )
                    return
            if self._wait_for_final:
                self.superseded_interims_skipped += 1
                return
            if self._pending_jit_task is not None and not self._pending_jit_task.done():
                self.superseded_interims_skipped += 1
            self._cancel_jit()
            self._cancel_sidecar()
            uid = getattr(frame, "user_id", "") or "default"
            self._active_user_id = uid
            self._finalized_src_by_user.pop(uid, None)
            full_src = (frame.text or "").strip()
            committed_prev = self._committed_prefix_by_user.get(uid, "").strip()
            if committed_prev:
                if full_src == committed_prev:
                    self.duplicates_suppressed += 1
                    self._discard_active()
                    return
                if full_src.startswith(committed_prev) and not has_incomplete_numeric_boundary(committed_prev, full_src):
                    src_for_jit = full_src[len(committed_prev):].strip()
                    if not src_for_jit:
                        self.duplicates_suppressed += 1
                        self._discard_active()
                        return
                else:
                    src_for_jit = full_src
            else:
                src_for_jit = full_src
            if self._active_seg is not None and (
                self._active_seg.sidecar_applied or self._active_seg.draft_source == "sidecar"
            ):
                self._discard_active()
            if self._active_seg is None:
                self._seq += 1
                seg = PendingSegment(
                    segment_id=f"seg-{self._seq}",
                    src_text=src_for_jit,
                    ref_text="",
                    src_start_ms=0.0,
                    src_end_ms=0.0,
                    created_ms=self._now_ms(),
                )
                self.fence.register(seg)
                self._active_seg = seg
            else:
                self._active_seg.src_text = src_for_jit
            ep = self.fence.capture_epoch(self._active_seg.segment_id)
            if ep is not None:
                self._pending_jit_task = asyncio.create_task(
                    self._jit_commit_after_hold(self._active_seg.segment_id, ep, uid, src_for_jit, full_src, direction)
                )
            return

        if isinstance(frame, TranscriptionFrame):
            final_src = (frame.text or "").strip()
            if self._enable_bargein_gating and self._is_playout_active():
                decision = classify_interrupt(final_src)
                if decision == "DUCK":
                    self.backchannels_ducked += 1
                    if self._on_duck_action is not None:
                        self._on_duck_action(0.25)
                    if self._emit_tts_settings:
                        await self.push_frame(
                            TTSUpdateSettingsFrame(settings={"gain": 0.25, "action": "DUCK"}),
                            direction,
                        )
                    return
                if decision == "PREEMPT":
                    self.hard_interrupts_preempted += 1
                    self.notify_playout_interrupted()

            self._cancel_jit()
            self._cancel_sidecar()
            uid = getattr(frame, "user_id", "") or "default"
            self._active_user_id = uid

            prev_final = self._finalized_src_by_user.get(uid)
            if prev_final is not None and final_src == prev_final:
                self.duplicates_suppressed += 1
                self._committed_prefix_by_user.pop(uid, None)
                self._committed_hyp_by_user.pop(uid, None)
                self._discard_active()
                return
            committed_prev = self._committed_prefix_by_user.get(uid, "").strip()
            if committed_prev:
                if final_src == committed_prev:
                    self.duplicates_suppressed += 1
                    self._finalized_src_by_user[uid] = final_src
                    self._committed_prefix_by_user.pop(uid, None)
                    self._committed_hyp_by_user.pop(uid, None)
                    self._discard_active()
                    return
                if final_src.startswith(committed_prev) and not has_incomplete_numeric_boundary(committed_prev, final_src):
                    tail_src = final_src[len(committed_prev):].strip()
                    if not tail_src:
                        self.duplicates_suppressed += 1
                        self._finalized_src_by_user[uid] = final_src
                        self._committed_prefix_by_user.pop(uid, None)
                        self._committed_hyp_by_user.pop(uid, None)
                        self._discard_active()
                        return
                    self.tails_emitted += 1
                    src_to_translate = tail_src
                else:
                    self.corrections_emitted += 1
                    src_to_translate = final_src
            else:
                src_to_translate = final_src

            b_ms, b_rate = self._compute_backlog()
            action = self.bp.decide(b_ms, b_rate)
            seg = self._active_seg
            if seg is None:
                self._seq += 1
                seg = PendingSegment(
                    segment_id=f"seg-{self._seq}",
                    src_text=src_to_translate,
                    ref_text="",
                    src_start_ms=0.0,
                    src_end_ms=0.0,
                    created_ms=self._now_ms(),
                )
                self.fence.register(seg)
            else:
                seg.src_text = src_to_translate
            ep = self.fence.capture_epoch(seg.segment_id)
            out_text = await self._translate_guarded(src_to_translate, action)
            if committed_prev and src_to_translate != final_src:
                prev_hyp = self._committed_hyp_by_user.get(uid, "")
                full_slots = self._slots_for(final_src)
                if full_slots and not self.guard.check(full_slots, f"{prev_hyp} {out_text}".strip())[0]:
                    self.guardrail_unresolved += 1
            if ep is not None:
                self.fence.try_update_draft(seg.segment_id, ep, out_text, source="final", covers_final=True)
            if self._sidecar_fn is not None and src_to_translate and out_text.strip():
                self._maybe_spawn_sidecar(seg, src_to_translate)
                budget_s = max(0.0, (self._sidecar_timeout_ms or 0.0) / 1000.0)
                if self._pending_sidecar_task is not None and budget_s > 0.0:
                    done, _ = await asyncio.wait({self._pending_sidecar_task}, timeout=budget_s)
                    if not done:
                        self.sidecar_timeouts += 1
                elif self._pending_sidecar_task is not None and not self._pending_sidecar_task.done():
                    self.sidecar_timeouts += 1
                self._cancel_sidecar()
                out_text = seg.draft_en
            self._active_seg = None
            self._committed_prefix_by_user.pop(uid, None)
            self._committed_hyp_by_user.pop(uid, None)
            self._finalized_src_by_user[uid] = final_src
            await self._emit_committed(seg, out_text, action, direction, is_final=True)
            return

        await self.push_frame(frame, direction)
