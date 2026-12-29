"""Drop-in LiveKit Agents 1.9 scheduling & consistency plugin (`DuplexBridgeLiveKitAgent`).

Plug directly into any `livekit-agents 1.9` `AgentSession` without replacing WebRTC, VAD, STT, or TTS:

    from duplex_bridge.livekit_adapter import DuplexBridgeLiveKitAgent, DuplexBridgeAudioOutputTap

    session = AgentSession(stt=..., llm=..., tts=...)
    tap = DuplexBridgeAudioOutputTap(next_in_chain=session.output.audio)
    session.output.audio = tap
    agent = DuplexBridgeLiveKitAgent(instructions="Simultaneous interpreter.", translator=my_translate, audio_tap=tap)
    await session.start(agent=agent)

Overrides native LiveKit 1.9 `Agent` hooks (`stt_node`, `llm_node`, `tts_node`) and hooks
`AudioOutput.on_playback_finished(playback_position=..., interrupted=...)` to deliver:
  - Debounced interim suppression & backchannel gating (`DUCK` without false interrupt)
  - Compress-first hysteresis backpressure (`1.00x` -> `1.00x + concise` -> `1.15x + concise`)
  - Optional WSOLA time-stretch inside `tts_node` (speed clamped to `[1.0, 1.15]`)
  - Non-blocking `asyncio.create_task()` background sidecar fenced by `EpochFence` + `CancellationToken`
  - O(1) lightweight lexical/slot `FactGuardrail` fast check (not a complete NLI prover)
  - Real `playback_position`-based unheard-constraint compensation (`[UNHEARD_CONSTRAINT]`)
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections import deque
from typing import Any, AsyncIterable, Awaitable, Callable, Deque, Dict, List, Optional, Set, Tuple, Union

import numpy as np
from livekit import rtc
from livekit.agents import Agent, llm, stt
from livekit.agents.voice import io as lk_io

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
    word_boundary_at_ms,
)


def _stretch_audio_frame(frame: rtc.AudioFrame, speed_ratio: float) -> rtc.AudioFrame:
    """Safely WSOLA time-stretch a mono/multi-channel int16 `rtc.AudioFrame` if long enough."""
    ratio = max(1.0, min(1.15, float(speed_ratio)))
    if ratio <= 1.01:
        return frame
    raw = bytes(frame.data)
    ch = max(1, int(frame.num_channels))
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1 or pcm.size < 4096:
        return frame
    try:
        import librosa

        stretched = librosa.effects.time_stretch(pcm, rate=ratio)
        pcm_i16 = np.clip(stretched * 32767.0, -32768, 32767).astype(np.int16)
        return rtc.AudioFrame(
            data=pcm_i16.tobytes(),
            sample_rate=frame.sample_rate,
            num_channels=ch,
            samples_per_channel=pcm_i16.size // ch,
        )
    except Exception:
        return frame


class DuplexBridgeAudioOutputTap(lk_io.AudioOutput):
    """Lightweight LiveKit 1.9 `AudioOutput` tap measuring real playback backlog & interruption cursor."""

    def __init__(
        self,
        next_in_chain: Optional[lk_io.AudioOutput] = None,
        *,
        sample_rate: int = 24000,
        label: str = "duplex_bridge_audio_tap",
        clock_fn: Optional[Callable[[], float]] = None,
        auto_finish_on_flush: bool = True,
    ) -> None:
        super().__init__(
            label=label,
            sample_rate=sample_rate,
            next_in_chain=next_in_chain,
            capabilities=lk_io.AudioOutputCapabilities(pause=True),
        )
        self._agent: Optional["DuplexBridgeLiveKitMixin"] = None
        self._clock_fn = clock_fn or (lambda: time.monotonic() * 1000.0)
        self._auto_finish_on_flush = auto_finish_on_flush
        self.cursor_end_ms: float = 0.0
        self.total_enqueued_ms: float = 0.0
        self.turn_enqueued_ms: float = 0.0
        self.captured_samples: int = 0
        self.last_playback_position_s: float = 0.0
        self.interruptions_seen: int = 0

    def attach_agent(self, agent: "DuplexBridgeLiveKitMixin") -> None:
        self._agent = agent

    def _now_ms(self) -> float:
        return float(self._clock_fn())

    def backlog_ms(self) -> float:
        return max(0.0, self.cursor_end_ms - self._now_ms())

    def is_playing(self) -> bool:
        return self.backlog_ms() > 0.0

    def record_audio_duration_ms(self, dur_ms: float) -> None:
        if dur_ms <= 0.0:
            return
        now = self._now_ms()
        if self.cursor_end_ms < now:
            self.cursor_end_ms = now
        self.cursor_end_ms += dur_ms
        self.total_enqueued_ms += dur_ms
        self.turn_enqueued_ms += dur_ms

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        dur_ms = (frame.samples_per_channel / max(1, frame.sample_rate)) * 1000.0
        self.captured_samples += frame.samples_per_channel * max(1, frame.num_channels)
        self.record_audio_duration_ms(dur_ms)
        if self.next_in_chain is not None:
            await self.next_in_chain.capture_frame(frame)

    def flush(self) -> None:
        super().flush()
        if self.next_in_chain is not None:
            self.next_in_chain.flush()
        elif self._auto_finish_on_flush:
            self.on_playback_finished(
                playback_position=self.turn_enqueued_ms / 1000.0,
                interrupted=False,
            )

    def clear_buffer(self) -> None:
        if self.next_in_chain is not None:
            self.next_in_chain.clear_buffer()
        self.turn_enqueued_ms = 0.0

    def pause(self) -> None:
        if self.next_in_chain is not None:
            self.next_in_chain.pause()

    def resume(self) -> None:
        if self.next_in_chain is not None:
            self.next_in_chain.resume()

    def on_playback_progressed(self, *, started_at: float, offset: float, duration: float) -> None:
        self.last_playback_position_s = max(0.0, float(offset))
        super().on_playback_progressed(started_at=started_at, offset=offset, duration=duration)

    def on_playback_finished(
        self,
        *,
        playback_position: float,
        interrupted: bool,
        synchronized_transcript: Optional[str] = None,
    ) -> None:
        pos_s = max(0.0, float(playback_position))
        self.last_playback_position_s = pos_s
        turn_ms = self.turn_enqueued_ms
        self.turn_enqueued_ms = 0.0
        if interrupted:
            self.interruptions_seen += 1
            self.cursor_end_ms = self._now_ms()
        if self._agent is not None:
            self._agent.handle_playback_finished(
                playback_position_s=pos_s,
                interrupted=interrupted,
                synchronized_transcript=synchronized_transcript,
                turn_total_ms=turn_ms if turn_ms > 0.0 else None,
            )
        super().on_playback_finished(
            playback_position=pos_s,
            interrupted=interrupted,
            synchronized_transcript=synchronized_transcript,
        )


def _extract_last_user_text(chat_ctx: llm.ChatContext) -> str:
    for item in reversed(chat_ctx.items):
        if getattr(item, "role", None) == "user":
            c = getattr(item, "content", "")
            return c if isinstance(c, str) else " ".join(str(x) for x in c)
    return ""


class DuplexBridgeLiveKitMixin:
    """Mixin adding DuplexBridge SI scheduling & consistency to any `livekit.agents.Agent`."""

    def init_duplex_bridge(
        self,
        *,
        translator: Optional[Callable[[str, bool], Union[str, Awaitable[str]]]] = None,
        sidecar_fn: Optional[Callable[[str, str], Awaitable[str]]] = None,
        backlog_fn: Optional[Callable[[], float]] = None,
        audio_tap: Optional[DuplexBridgeAudioOutputTap] = None,
        on_backpressure_action: Optional[Callable[[BackpressureAction], None]] = None,
        on_duck_action: Optional[Callable[[float], None]] = None,
        terms_fn: Optional[Callable[[str], List[str]]] = None,
        bilingual_terms: Optional[Dict[str, List[str]]] = None,
        jit_hold_ms: float = 0.0,
        sidecar_budget_ms: float = 80.0,
        enable_bargein_gating: bool = False,
        enable_wsola_stretch: bool = False,
        clock_fn: Optional[Callable[[], float]] = None,
        l1_enter_ms: float = 1100.0,
        l2_enter_ms: float = 4500.0,
        hysteresis_ms: float = 450.0,
    ) -> None:
        self._translator = translator
        self._sidecar_fn = sidecar_fn
        self._backlog_fn = backlog_fn
        self._audio_tap: Optional[DuplexBridgeAudioOutputTap] = None
        self._on_bp_action = on_backpressure_action
        self._on_duck_action = on_duck_action
        self._terms_fn = terms_fn or (lambda _: [])
        self._bilingual_terms = bilingual_terms or {}
        self._jit_hold_ms = jit_hold_ms
        self._sidecar_budget_ms = sidecar_budget_ms
        self._enable_bargein_gating = enable_bargein_gating
        self._enable_wsola_stretch = enable_wsola_stretch
        self._clock_fn = clock_fn or (lambda: time.monotonic() * 1000.0)

        self.bp = BackpressureController(
            l1_enter_ms=l1_enter_ms,
            l2_enter_ms=l2_enter_ms,
            hysteresis_ms=hysteresis_ms,
        )
        self.guard = FactGuardrail()
        self.fence = EpochFence()
        self._backlog_hist: Deque[Tuple[float, float]] = deque(maxlen=32)
        self._detached_tasks: Set[asyncio.Task] = set()
        self._seq: int = 0
        self._last_interim_text: str = ""
        self._active_spoken_text: str = ""
        self._active_spoken_total_ms: float = 0.0
        self._active_spoken_start_ms: float = 0.0
        self._last_bp_action: BackpressureAction = self.bp.current_action()
        self.pending_constraints: Deque[str] = deque()

        # Telemetry counters
        self.translator_calls: int = 0
        self.guardrail_fallbacks: int = 0
        self.guardrail_unresolved: int = 0
        self.sidecar_calls: int = 0
        self.sidecar_wins: int = 0
        self.sidecar_timeouts: int = 0
        self.sidecar_rejected_guardrail: int = 0
        self.sidecar_rejected_verbose: int = 0
        self.superseded_interims_skipped: int = 0
        self.backchannels_ducked: int = 0
        self.hard_interrupts_preempted: int = 0
        self.compensations_injected: int = 0

        if audio_tap is not None:
            self.attach_audio_tap(audio_tap)

    def attach_audio_tap(self, tap: DuplexBridgeAudioOutputTap) -> None:
        self._audio_tap = tap
        tap.attach_agent(self)

    def _now_ms(self) -> float:
        return float(self._clock_fn())

    def _track(self, task: asyncio.Task) -> None:
        self._detached_tasks.add(task)
        task.add_done_callback(self._detached_tasks.discard)

    def _compute_backlog(self) -> Tuple[float, float]:
        now_ms = self._now_ms()
        if self._backlog_fn is not None:
            b_ms = max(0.0, float(self._backlog_fn()))
        elif self._audio_tap is not None:
            b_ms = self._audio_tap.backlog_ms()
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
        if self._audio_tap is not None and self._audio_tap.is_playing():
            return True
        if self._active_spoken_text and self._active_spoken_total_ms > 0.0:
            elapsed = self._now_ms() - self._active_spoken_start_ms
            if 0.0 <= elapsed < self._active_spoken_total_ms:
                return True
        return False

    def _slots_for(self, src_text: str):
        return extract_pinned_slots(
            src_text,
            self._terms_fn(src_text),
            bilingual_terms=self._bilingual_terms,
        )

    async def _call_translator(self, src_text: str, concise: bool) -> str:
        assert self._translator is not None
        res = self._translator(src_text, concise)
        if inspect.isawaitable(res):
            res = await res
        return str(res)

    async def _translate_guarded(self, src_text: str, action: BackpressureAction) -> str:
        assert self._translator is not None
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

    def handle_playback_finished(
        self,
        playback_position_s: float,
        interrupted: bool,
        synchronized_transcript: Optional[str] = None,
        *,
        turn_total_ms: Optional[float] = None,
    ) -> Optional[str]:
        """Hook called by `DuplexBridgeAudioOutputTap.on_playback_finished()`."""
        if not interrupted:
            self._active_spoken_text = ""
            self._active_spoken_total_ms = 0.0
            return None
        spoken = synchronized_transcript or self._active_spoken_text
        if not spoken:
            return None
        played_ms = max(0.0, float(playback_position_s) * 1000.0)
        total_ms = turn_total_ms if (turn_total_ms and turn_total_ms > 0.0) else self._active_spoken_total_ms
        if total_ms <= 0.0:
            total_ms = estimate_tts_duration_ms(spoken, speed_ratio=1.0)
        heard, unheard, _, _ = word_boundary_at_ms(spoken, played_ms, total_ms)
        heard_norm = _normalize_text(heard)
        unheard_norm = _normalize_text(unheard)
        self.hard_interrupts_preempted += 1
        self._active_spoken_text = ""
        self._active_spoken_total_ms = 0.0
        if not unheard_norm.strip():
            return None
        boundary = (
            f"{last_clause_of(heard_norm)} {unheard_norm}".strip()
            if (heard_norm and not heard_norm.rstrip().endswith((".", "!", "?", ";")))
            else unheard_norm
        )
        missed = sorted(set(m.group(0).lower() for m in _CRITICAL_MODIFIER_EN_RE.finditer(boundary)))
        constraint = reconstruct_boundary_constraint(unheard_norm, missed, heard_norm) if missed else ""
        if constraint:
            tag = f"[UNHEARD_CONSTRAINT]: {constraint}"
            self.pending_constraints.append(tag)
            return tag
        return None

    def _apply_pending_compensation(self, out_text: str) -> str:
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

    async def filter_stt_events(self, events: AsyncIterable[stt.SpeechEvent | str]) -> AsyncIterable[stt.SpeechEvent | str]:
        """Deduplicate rapid interims and suppress backchannel (`DUCK`) false interrupts."""
        async for ev in events:
            if isinstance(ev, str):
                text = ev
                is_interim = False
            else:
                text = ev.alternatives[0].text if getattr(ev, "alternatives", None) else ""
                is_interim = ev.type == stt.SpeechEventType.INTERIM_TRANSCRIPT
                if ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                    self._last_interim_text = ""

            if self._enable_bargein_gating and text and self._is_playout_active():
                if classify_interrupt(text) == "DUCK":
                    self.backchannels_ducked += 1
                    if self._on_duck_action is not None:
                        self._on_duck_action(0.25)
                    continue

            if is_interim:
                norm = text.strip()
                if norm and norm == self._last_interim_text:
                    self.superseded_interims_skipped += 1
                    continue
                self._last_interim_text = norm
            yield ev

    async def stt_node(self, audio: AsyncIterable[rtc.AudioFrame], model_settings: Any):
        raw = Agent.default.stt_node(self, audio, model_settings)  # type: ignore[arg-type]
        if asyncio.iscoroutine(raw):
            raw = await raw
        if raw is None:
            return
        async for ev in self.filter_stt_events(raw):
            yield ev

    async def llm_node(
        self,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        model_settings: Any,
    ):
        src_text = _extract_last_user_text(chat_ctx).strip()
        if self._enable_bargein_gating and src_text and self._is_playout_active():
            if classify_interrupt(src_text) == "DUCK":
                self.backchannels_ducked += 1
                if self._on_duck_action is not None:
                    self._on_duck_action(0.25)
                return

        if self._jit_hold_ms > 0.0:
            await asyncio.sleep(self._jit_hold_ms / 1000.0)

        b_ms, b_rate = self._compute_backlog()
        action = self.bp.decide(b_ms, b_rate)
        self._last_bp_action = action
        if self._on_bp_action is not None:
            self._on_bp_action(action)

        self._seq += 1
        seg = PendingSegment(
            segment_id=f"lk-{self._seq}",
            src_text=src_text,
            ref_text="",
            src_start_ms=0.0,
            src_end_ms=0.0,
            created_ms=self._now_ms(),
        )
        self.fence.register(seg)
        turn_inc = self.fence.incarnation_of(seg.segment_id)
        ep0 = self.fence.capture_epoch(seg.segment_id, expected_incarnation=turn_inc)

        if self._translator is not None:
            draft = await self._translate_guarded(src_text, action)
        else:
            # Delegate transparently to LiveKit's default LLM node when no fast translator is given
            parts: List[str] = []
            llm_ctx = chat_ctx
            if self.pending_constraints and hasattr(chat_ctx, "copy") and hasattr(chat_ctx, "add_message"):
                llm_ctx = chat_ctx.copy()
                llm_ctx.add_message(
                    role="system",
                    content=(
                        f"{self.pending_constraints[0]}\n"
                        "The listener interrupted before hearing this critical qualifier. "
                        "Briefly acknowledge and preserve it in your reply."
                    ),
                )
            stream = Agent.default.llm_node(self, llm_ctx, tools, model_settings)  # type: ignore[arg-type]
            if asyncio.iscoroutine(stream):
                stream = await stream
            if stream is not None:
                async for chunk in stream:
                    if isinstance(chunk, str):
                        parts.append(chunk)
                    elif hasattr(chunk, "delta") and chunk.delta and chunk.delta.content:
                        parts.append(chunk.delta.content)
            draft = "".join(parts)
            slots = self._slots_for(src_text)
            if not self.guard.check(slots, draft)[0]:
                self.guardrail_unresolved += 1

        if ep0 is not None:
            self.fence.try_update_draft(seg.segment_id, ep0, draft, source="final", covers_final=True)

        # Optional non-blocking slow sidecar fenced under strict budget
        if self._sidecar_fn is not None and src_text and draft.strip():
            self.sidecar_calls += 1
            sc_tok = CancellationToken()
            sc_ep = self.fence.capture_epoch(seg.segment_id, expected_incarnation=turn_inc)
            slots = self._slots_for(src_text)
            base_len = len(draft)

            async def _run_sc() -> None:
                try:
                    refined = await self._sidecar_fn(src_text, draft)
                    if not refined or not refined.strip():
                        return
                    if base_len > 0 and len(refined) > int(base_len * 1.15) + 4:
                        self.sidecar_rejected_verbose += 1
                        return
                    if slots and not self.guard.check(slots, refined)[0]:
                        self.sidecar_rejected_guardrail += 1
                        return
                    if sc_ep is not None and self.fence.try_update_draft(
                        seg.segment_id, sc_ep, refined, source="sidecar_refine", is_sidecar=True, token=sc_tok
                    ):
                        self.sidecar_wins += 1
                except asyncio.CancelledError:
                    return

            sc_task = asyncio.create_task(_run_sc())
            budget_s = max(0.0, self._sidecar_budget_ms / 1000.0)
            if budget_s > 0.0:
                done, _ = await asyncio.wait({sc_task}, timeout=budget_s)
                if not done:
                    sc_tok.cancel()
                    sc_task.cancel()
                    self.sidecar_timeouts += 1
                    self._track(sc_task)
            else:
                if not sc_task.done():
                    sc_tok.cancel()
                    sc_task.cancel()
                    self.sidecar_timeouts += 1
                    self._track(sc_task)

        final_text = seg.draft_en
        if self.pending_constraints:
            final_text = self._apply_pending_compensation(final_text)

        self.fence.transition(seg.segment_id, SegmentState.COMMITTED, expected_incarnation=turn_inc)
        if final_text.strip():
            self._active_spoken_text = final_text
            self._active_spoken_start_ms = self._now_ms()
            self._active_spoken_total_ms = estimate_tts_duration_ms(final_text, action.speed_ratio)
        self.fence.transition(seg.segment_id, SegmentState.PLAYED, expected_incarnation=turn_inc)

        if final_text:
            yield final_text

    async def tts_node(self, text: AsyncIterable[str], model_settings: Any):
        raw = Agent.default.tts_node(self, text, model_settings)  # type: ignore[arg-type]
        if asyncio.iscoroutine(raw):
            raw = await raw
        if raw is None:
            return
        async for frame in raw:
            if self._enable_wsola_stretch and self._last_bp_action.speed_ratio > 1.01:
                frame = _stretch_audio_frame(frame, self._last_bp_action.speed_ratio)
            yield frame


class DuplexBridgeLiveKitAgent(DuplexBridgeLiveKitMixin, Agent):
    """Ready-to-use LiveKit 1.9 `Agent` subclass bundling all DuplexBridge SI scheduling hooks."""

    def __init__(
        self,
        *,
        instructions: str,
        translator: Optional[Callable[[str, bool], Union[str, Awaitable[str]]]] = None,
        sidecar_fn: Optional[Callable[[str, str], Awaitable[str]]] = None,
        backlog_fn: Optional[Callable[[], float]] = None,
        audio_tap: Optional[DuplexBridgeAudioOutputTap] = None,
        on_backpressure_action: Optional[Callable[[BackpressureAction], None]] = None,
        on_duck_action: Optional[Callable[[float], None]] = None,
        terms_fn: Optional[Callable[[str], List[str]]] = None,
        bilingual_terms: Optional[Dict[str, List[str]]] = None,
        jit_hold_ms: float = 0.0,
        sidecar_budget_ms: float = 80.0,
        enable_bargein_gating: bool = False,
        enable_wsola_stretch: bool = False,
        clock_fn: Optional[Callable[[], float]] = None,
        l1_enter_ms: float = 1100.0,
        l2_enter_ms: float = 4500.0,
        hysteresis_ms: float = 450.0,
        **agent_kwargs: Any,
    ) -> None:
        super().__init__(instructions=instructions, **agent_kwargs)
        self.init_duplex_bridge(
            translator=translator,
            sidecar_fn=sidecar_fn,
            backlog_fn=backlog_fn,
            audio_tap=audio_tap,
            on_backpressure_action=on_backpressure_action,
            on_duck_action=on_duck_action,
            terms_fn=terms_fn,
            bilingual_terms=bilingual_terms,
            jit_hold_ms=jit_hold_ms,
            sidecar_budget_ms=sidecar_budget_ms,
            enable_bargein_gating=enable_bargein_gating,
            enable_wsola_stretch=enable_wsola_stretch,
            clock_fn=clock_fn,
            l1_enter_ms=l1_enter_ms,
            l2_enter_ms=l2_enter_ms,
            hysteresis_ms=hysteresis_ms,
        )
