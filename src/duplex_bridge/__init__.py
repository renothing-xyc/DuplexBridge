"""DuplexBridge: Real-time, full-duplex simultaneous interpretation Agent Harness.

Drop-in scheduling & consistency layer applying Skydive's core insight:
while the Agent reasons, the real audio clock keeps advancing and spoken
audio is irreversible.
"""

from .audio_clock import PCMPlayoutClock, PlayEvent, real_preemption_test, verify_compensation_preserved
from .epoch_fence import (
    ALLOWED_TRANSITIONS,
    CancellationToken,
    EpochFence,
    PendingSegment,
    SegmentState,
)
from .events import CausalDependencyTracker, CoverageLedger, StreamEvent, EventKind
from .live_engine import LiveAsyncRuntime, LiveBargeInTurnResult, LiveTurnResult
from .primitives import (
    BackpressureAction,
    BackpressureController,
    FactGuardrail,
    PinnedSlot,
    estimate_tts_duration_ms,
    extract_pinned_slots,
)
from .runtime import DuplexBridgeConfig, DuplexBridgeSession, SessionMetrics

__all__ = [
    "ALLOWED_TRANSITIONS",
    "BackpressureAction",
    "BackpressureController",
    "CancellationToken",
    "CausalDependencyTracker",
    "CoverageLedger",
    "DuplexBridgeAudioOutputTap",
    "DuplexBridgeConfig",
    "DuplexBridgeFrameProcessor",
    "DuplexBridgeLiveKitAgent",
    "DuplexBridgeLiveKitMixin",
    "DuplexBridgeSession",
    "EpochFence",
    "EventKind",
    "FactGuardrail",
    "LiveAsyncRuntime",
    "LiveBargeInTurnResult",
    "LiveTurnResult",
    "PCMPlayoutClock",
    "PendingSegment",
    "PinnedSlot",
    "PlayEvent",
    "PlayoutClockTap",
    "SegmentState",
    "SessionMetrics",
    "StreamEvent",
    "estimate_tts_duration_ms",
    "extract_pinned_slots",
    "real_preemption_test",
    "verify_compensation_preserved",
]


def __getattr__(name: str):
    if name in ("DuplexBridgeFrameProcessor", "PlayoutClockTap"):
        from . import pipecat_adapter

        return getattr(pipecat_adapter, name)
    if name in ("DuplexBridgeLiveKitAgent", "DuplexBridgeLiveKitMixin", "DuplexBridgeAudioOutputTap"):
        from . import livekit_adapter

        return getattr(livekit_adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
