# DuplexBridge

**Drop-in scheduling and barge-in control plugin for `pipecat-ai` (1.19+) and `livekit-agents` (1.9+).**

Keep your existing WebRTC transport, VAD, STT, and TTS stack while adding two composable runtime capabilities in 5 lines of code: **bounded-lag continuous-speech scheduling** and **full-duplex barge-in recovery**.

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Features

### 1. Continuous-Speech Scheduling (Simultaneous Interpretation & Long-Form Streaming)

- **Playout Watermark & Hysteresis Backpressure**: Probes downstream TTS audio frames to track real playout backlog and dynamically switches between faithful and concise modes to keep lag bounded during continuous fast speech.
- **JIT Shadow-Window Commit**: Optional streaming mode that absorbs rapid interim ASR updates before speaking (`109 → 4` rewrites on `law`, `94 → 13` on `tech`), or zero rewrites in `Final+Tap` mode.
- **Non-Blocking `EpochFence` & O(1) `FactGuardrail`**: Runs slow terminology/refinement sidecars off the critical path with deadline cancellation, and verifies numbers, percentages, currencies, magnitudes (`万`/`亿`), negations, and terminology before playout.

### 2. Full-Duplex Barge-In Control (Interactive Voice Agents, Optional)

Enable via `enable_bargein_gating=True` for bidirectional meetings and conversational voice agents (off by default for unidirectional SI):

- **Backchannel Ducking**: Distinguishes listener backchannels (`"uh-huh"`, `"嗯"`) from hard interruptions, ducking playback without false interrupts (`0/10`).
- **Unheard-Constraint Recovery**: Tracks the exact interrupted playback position, injects `[UNHEARD_CONSTRAINT]` into `chat_ctx` for LiveKit conversational LLM turns, and falls back to a deterministic `"Just to clarify: ..."` prefix for custom `translator` pipelines (`20/20`).

## Installation

Requires **Python 3.11–3.14** (aligned with `pipecat-ai 1.19+` and `livekit-agents 1.9+`).

```bash
pip install -e ".[pipecat]"   # Pipecat 1.19+ plugin
pip install -e ".[livekit]"   # LiveKit Agents 1.9+ plugin
pip install -e ".[all]"       # Both plugins
```

## Quickstart

`translator` accepts either an `async def my_translate(text: str, concise: bool) -> str` coroutine (recommended to avoid blocking the event loop) or a synchronous `(str, bool) -> str` callable.

### Pipecat (`DuplexBridgeFrameProcessor` + `PlayoutClockTap`)

```python
from pipecat.pipeline.pipeline import Pipeline
from duplex_bridge import DuplexBridgeFrameProcessor, PlayoutClockTap

async def my_translate(text: str, concise: bool) -> str:
    ...

duplex = DuplexBridgeFrameProcessor(
    translator=my_translate,
    wait_for_final=True,  # set False for streaming JIT shadow-window mode
)
tap = PlayoutClockTap(duplex)  # probes downstream TTS audio frames automatically
pipeline = Pipeline([stt, duplex, tts, tap, transport.output()])
```

### LiveKit Agents (`DuplexBridgeLiveKitAgent` + `DuplexBridgeAudioOutputTap`)

```python
from livekit.agents import AgentSession
from duplex_bridge import DuplexBridgeAudioOutputTap, DuplexBridgeLiveKitAgent

session = AgentSession(stt=my_stt, tts=my_tts)
tap = DuplexBridgeAudioOutputTap(next_in_chain=session.output.audio)  # wrap existing WebRTC output
agent = DuplexBridgeLiveKitAgent(
    instructions="Simultaneous interpreter.",
    translator=my_translate,
    audio_tap=tap,
)
session.output.audio = tap
await session.start(agent=agent)
```

### Interactive CLI Demo

```bash
duplex-bridge demo
```

## Pipeline Architecture

```mermaid
flowchart LR
    STT["STT / VAD\n(Pipecat or LiveKit)"] --> DB["DuplexBridge Plugin\n(JIT Hold + EpochFence +\nHysteresis BP + FactGuardrail)"]
    DB <-->|"non-blocking task\n(deadline-cancelled)"| SC["Sidecar Refiner\n(optional)"]
    DB --> TTS["TTS"]
    TTS --> TAP["PlayoutClockTap /\nAudioOutputTap"]
    TAP -->|"live backlog + cursor"| DB
    TAP --> OUT["WebRTC Output"]
```

## Benchmarks

Evaluated on ByteDance RealSI zh→en talks (302 clauses / 15.36 min) with an identical frozen model stack, `20%` deterministic `+2.0s` sidecar spikes (`seed=42`), **0 causal violations**, **0 source-order violations**, and **100% clause coverage (0 dropped utterances)**. Full protocol and ablations are in [`docs/EVAL_PROTOCOL.md`](docs/EVAL_PROTOCOL.md).

### 1. Continuous-Speech Unidirectional SI — Pipecat 1.19 & Streaming Core

| Talk | Configuration | P95 Lag ↓ | Slope (s/m) ↓ | BLEU ↑ | chrF ↑ | Rev ↓ | P99 Spike Δ ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| `law` (277.6s) | Pipecat Native (Final) | 152.99s | +34.88 | 18.97 | 50.56 | 0 | — |
| `law` (277.6s) | Pipecat Native (Eager) | 220.03s | +50.44 | 11.33 | 45.69 | 109 | — |
| `law` (277.6s) | Pipecat Native (SyncSidecar + Spikes) | 152.65s¹ | +34.92 | **19.21** | **50.98** | 0 | 0.0ms¹ |
| `law` (277.6s) | **`Pipecat + DuplexBridge (Final+Tap + AsyncSidecar + Spikes)`** | **14.30s** | **+1.08** | 18.73 | 44.07⁴ | **0** | **0.0ms** |
| `law` (277.6s) | `DuplexBridge Core (Streaming JIT + AsyncSidecar + Spikes)` | 15.55s | +1.04 | 18.16 | 43.80⁴ | **4** | **0.0ms** |
| `tech` (322.3s) | Pipecat Native (Final) | 105.60s | +18.64 | 17.37 | **50.75** | 0 | — |
| `tech` (322.3s) | Pipecat Native (Eager) | 143.42s | +25.52 | 14.15 | 48.92 | 94 | — |
| `tech` (322.3s) | Pipecat Native (SyncSidecar + Spikes) | 104.37s¹ | +17.80 | 17.66 | 50.53 | 0 | 2000.0ms |
| `tech` (322.3s) | **`Pipecat + DuplexBridge (Final+Tap + AsyncSidecar + Spikes)`** | **12.45s** | **+0.75** | **18.45** | 43.75⁴ | **0** | **700.0ms²** |
| `tech` (322.3s) | `DuplexBridge Core (Streaming JIT + AsyncSidecar + Spikes)` | **11.23s** | **+0.09** | 17.59 | 44.51⁴ | **13** | 700.0ms² |
| `fin` (321.4s) | Pipecat Native (Final) | 13.63s | +0.12 | 15.11 | **59.41** | 0 | — |
| `fin` (321.4s) | Pipecat Native (Eager) | 27.50s | +3.87 | 10.15 | 55.44 | 62 | — |
| `fin` (321.4s) | Pipecat Native (SyncSidecar + Spikes) | 11.64s¹ | +0.52 | 16.95 | 59.31 | 0 | 2000.0ms |
| `fin` (321.4s) | **`Pipecat + DuplexBridge (Final+Tap + AsyncSidecar + Spikes)`** | **8.73s** | **+0.00** | **23.15³** | 59.10 | **0** | **280.0ms²** |
| `fin` (321.4s) | `DuplexBridge Core (Streaming JIT + AsyncSidecar + Spikes)` | 8.78s | +0.24 | 11.35 | 55.58 | 36 | **0.0ms** |

### 2. Continuous-Speech Unidirectional SI — LiveKit Agents 1.9

| Talk | Configuration | P95 Lag ↓ | Slope (s/m) ↓ | BLEU ↑ | chrF ↑ | P99 Spike Δ ↓ |
|---|---|---:|---:|---:|---:|---:|
| `law` (277.6s) | LiveKit Native (Default) | 152.99s | +34.88 | 18.97 | 50.56 | — |
| `law` (277.6s) | LiveKit Native (SyncSidecar + Spikes) | 152.65s¹ | +34.92 | **19.21** | **50.98** | 0.0ms¹ |
| `law` (277.6s) | **`LiveKit + DuplexBridge (Final+Tap + AsyncSidecar + Spikes)`** | **19.19s** | **+2.38** | 18.70 | 44.00⁴ | **0.0ms** |
| `tech` (322.3s) | LiveKit Native (Default) | 105.60s | +18.64 | 17.37 | **50.75** | — |
| `tech` (322.3s) | LiveKit Native (SyncSidecar + Spikes) | 104.37s¹ | +17.80 | 17.66 | 50.53 | 2000.0ms |
| `tech` (322.3s) | **`LiveKit + DuplexBridge (Final+Tap + AsyncSidecar + Spikes)`** | **11.25s** | **+0.42** | **17.82** | 44.01⁴ | **31.7ms²** |
| `fin` (321.4s) | LiveKit Native (Default) | 13.63s | +0.12 | 15.11 | **59.41** | — |
| `fin` (321.4s) | LiveKit Native (SyncSidecar + Spikes) | 11.64s¹ | +0.52 | **16.95** | 59.31 | 2000.0ms |
| `fin` (321.4s) | **`LiveKit + DuplexBridge (Final+Tap + AsyncSidecar + Spikes)`** | **9.69s** | **+0.18** | 14.23³ | 57.79 | **0.0ms** |

**Notes on benchmark dynamics:**
1. **Why `SyncSidecar + Spikes` shows slightly lower P95 than `Native (Final)`**: The sidecar refiner produces ~9% shorter English audio on `fin` (6.29M vs 6.89M TTS samples), draining the queue faster on average even though spiked utterances suffer full `+2000ms` stalls (`stall_count` rises `11 → 16`). On `law`, the 152s native backlog masks a 2s spike inside the queue (`0.0ms` paired Δ).
2. **Why `DuplexBridge` P99 Spike Δ is `31.7–700ms` instead of `2000ms`**: `EpochFence` cancels spiked sidecar tasks without blocking; the remaining delta comes solely from the TTS duration difference between the fast draft and the skipped sidecar refinement, not from pipeline stalls.
3. **Why `fin` BLEU differs between Pipecat (`23.15`) and LiveKit (`14.23`)**: Pipecat's frame-level `PlayoutClockTap` and LiveKit's turn-level `AgentSession` tap sample playout backlog at different points in the turn lifecycle, triggering concise mode at different frequencies. On a 66-clause talk, corpus BLEU is sensitive to length/n-gram variance, while character-level `chrF` remains consistent (`59.10` vs `57.79`).
4. **Compression vs. bounded-lag trade-off (`chrF`)**: On high-speech-rate talks (`law`, `tech`), concise mode trims peripheral modifiers to keep TTS playout bounded, trading ~6.5–7.0 `chrF` points vs. unbounded FIFO queuing while `FactGuardrail` preserves numbers, percentages, currencies, negations, and terminology.

### 3. Bidirectional / Interactive Full-Duplex Barge-In Gate (30 Items)

Evaluated separately for interactive interpreting and conversational voice agent deployments (`10` listener backchannels + `20` mid-sentence barge-ins):

| Plugin | Backchannel False Interrupts ↓ | Hard Interrupts Preempted ↑ | Unheard Constraint Injected ↑ |
|---|---:|---:|---:|
| `Pipecat 1.19 + DuplexBridge` | **`0/10 (0.0%)`** | **`20/20`** | **`20/20`** |
| `LiveKit 1.9 + DuplexBridge` | **`0/10 (0.0%)`** | **`20/20`** | **`20/20`** |

## Audio Demos (`assets/`)

Stereo mixes (left channel = source Chinese, right channel = interpreted English, 70s excerpts):

- **LiveKit (`law`, high-rate speech)**: [`demo1_livekit_native_law.mp3`](assets/demo1_livekit_native_law.mp3) vs [`demo1_livekit_duplex_law.mp3`](assets/demo1_livekit_duplex_law.mp3)
- **Pipecat (`tech`, `+2s` sidecar spikes)**: [`demo2_pipecat_native_tech_spike.mp3`](assets/demo2_pipecat_native_tech_spike.mp3) vs [`demo2_pipecat_duplex_tech_spike.mp3`](assets/demo2_pipecat_duplex_tech_spike.mp3)

## Project Layout

```text
src/duplex_bridge/   # Core primitives + Pipecat & LiveKit drop-in plugins
docs/EVAL_PROTOCOL.md
assets/              # Stereo MP3 demo clips
```

## License

[MIT](LICENSE)
