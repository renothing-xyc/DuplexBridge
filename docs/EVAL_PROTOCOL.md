# Evaluation Protocol & Detailed Audit Notes

This document records the offline evaluation protocol, 3-tier ablations, sidecar provenance, historical GPU reference snapshots, and known scope boundaries behind `results/plugin_bench.json` and `results/real_framework_bench.json`.

---

## 1. Core Fairness Rules

- **Identical frozen model stack (`paid_api_calls = 0`)**: Every framework and plugin configuration consumes the exact same frozen translation outputs from ByteDance RealSI (`zh2en-05-law`, `zh2en-01-tech`, `zh2en-04-fin`; 302 clauses / 15.36 min).
- **Offline banks**:
  - `results/offline_partial_bank.json`: **551** entries (505 causal prefix-first fragments + 46 legacy entries; 3 overlap keys defer to `offline_llm_bank.json`).
  - `results/offline_llm_bank.json`: **319** full-utterance entries including **77** stored `sidecar` refinements.
- **Strict causal & physical invariants**:
  - Zero causal violations (`commit_ms >= required_ready_ms`, `play_start_ms >= commit_ms + tts_proc_ms`, monotonic commits).
  - Zero physical source-order violations (evaluated post-hoc by `(min_src_start_ms, first_seen_idx, unit_id)`, cleanly separated from online arrival-order scheduling inside `DuplexBridgeSession`).
  - `100%` clause coverage (`unit_coverage_ratio == 1.0`, zero dropped utterances).
- **Deterministic tail-spike injection**: `20%` of eligible units receive a `+2000ms` slow-sidecar latency spike (`seed=42`). Paired `P99 Δ` measures `P99(abs(play_start_spike - play_start_clean))`.
- **Calibrated TTS duration model**: Syllable-weighted speech duration estimator (`duplex_bridge.primitives.estimate_tts_duration_ms`).

---

## 2. Interactive Demo & Recorded Snapshots

`results/plugin_bench.json` and `results/real_framework_bench.json` archive the recorded offline benchmark outputs from this evaluation protocol. To run the built-in in-process asyncio demo locally:

```bash
duplex-bridge demo
```

---

## 3. Sidecar Provenance & Guardrail Unresolved Records (3-Tier Reference)

Inside `results/real_framework_bench.json` (`DuplexBridge-Full`, spiked runs):

| Talk | Accepted | Text-Changed | From 77 Cached Sidecars | From Faithful Fallback | `guardrail_unresolved` |
|---|---:|---:|---:|---:|---:|
| `zh2en-05-law` | 9 | 6 | 8 | 1 | 0 |
| `zh2en-01-tech` | 4 | 1 | 1 | 3 | 1 |
| `zh2en-04-fin` | 3 | 2 | 3 | 0 | 4 |

- Note: on spiked `zh2en-01-tech`, the sole text-changing accepted sidecar output came from the faithful fallback entry.
- Clean guarded vs no-sidecar `DuplexBridge` BLEU delta on `zh2en-01-tech`: `17.75 -> 18.64` (`+0.89`).
- `zh2en-01-tech` spiked ripple: `21` shifted units, `P99 = 1375.5ms`, `max = 1546.9ms` (vs `1625.7ms` `TimeoutSidecar` and `2000.0ms` `SyncSidecar`).
- Partial→final transitions: `109` (`law`), `95` (`tech`, 94 changed + 1 exact match), `63` (`fin`, 62 changed + 1 exact match).
- `FactGuardrail` unresolved records: `zh2en-01-tech` (`s23-u0`, missing lexical negation cue), `zh2en-04-fin` (`s16-u1` `零八年` normalized to `2008` vs `'08`, and word-split tail fragments `s16-u0`, `s18-u0`). `haven't` on `s25-u0` is recognized as a valid negation.

---

## 4. Verification Gates (`results/real_framework_bench.json`)

- **Prefix-first causal invariance**: `PASSED` (13 early commits unchanged when raw future units past `zh2en-05-law-s4-u2` are mutated before stream construction).
- **Fact-dense 20-item / 43-slot test** (`duplex_bridge.primitives.FactGuardrail`): slot recall `76.74% -> 100.0%` (`10/10` rescued, `0/10` false blocks).
- **Real-time in-process asyncio preemption** (`pace_ratio=1.0`, 20ms PCM ring buffer, 5 trials): `p50=20.888ms / p95=20.969ms` (excludes live TTS synthesis, OS audio drivers, hardware DAC buffers, and network RTT).
- **30-item barge-in & backchannel plugin gate** (`data/duplex_bargein_30.json`):
  - `Pipecat-1.19 + DuplexBridge Plugin`: `0/10` false interrupts, `20/20` preempted, `20/20` unheard-constraint injected.
  - `LiveKit-1.9 + DuplexBridge Plugin`: `0/10` false interrupts, `20/20` preempted, `20/20` unheard-constraint injected.

---

## 5. Historical GPU Reference Snapshots (NVIDIA A100-SXM4-80GB)

Saved under `results/colab_gpu/{colab_metrics,seamless_metrics}.json` (pre-plugin historical snapshots — qualitative cross-backbone references only):

- **Cascade (`faster-whisper large-v3-turbo` + `Qwen2.5-7B-Instruct` BF16 + `Kokoro-82M`)**:
  - `zh2en-05-law`: `OpenLoop-FIFO` P95 `25.74s` / BLEU `14.48` / leak `39/42`; `Sync-Slow` P95 `23.10s` / `p99_Δ 2457.4ms`; `DuplexBridge` P95 `4.92s` / BLEU `17.46` / leak `15/42` / `p99_Δ 0.0ms`.
  - `zh2en-01-tech`: `OpenLoop-FIFO` P95 `8.33s`; `Sync-Slow` P95 `10.50s` / `p99_Δ 2654.5ms`; `DuplexBridge` P95 `5.79s` / BLEU `18.60` / `p99_Δ 166.3ms`.
- **Dedicated 2.3B S2ST (`facebook/seamless-m4t-v2-large` FP16)**:
  - `zh2en-05-law`: `OpenLoop-FIFO` P95 `5.95s` / BLEU `10.05` / leak `77/77`; `DuplexBridge` P95 `4.42s` / BLEU `10.85` / leak `48/77`.
  - `zh2en-01-tech`: `OpenLoop-FIFO` P95 `6.51s` / BLEU `8.35` / leak `67/68`; `DuplexBridge` P95 `5.93s` / BLEU `9.63` / leak `59/68`.

---

## 6. Guardrail & Benchmark Scope

- `FactGuardrail` and `verify_compensation_preserved` are **O(1) lightweight lexical/slot fast guardrails**, NOT complete NLI semantic provers.
- LiveKit offline benchmarks invoke `AgentSession.run(input_modality="text")` and verify `DuplexBridgeAudioOutputTap.on_playback_finished(...)` directly; live WebRTC acoustic echo cancellation and network jitter are out of scope for offline replay.
- `results/blind_test/` & `results/showcase/` contain large local WAV renders (excluded via `.gitignore`); compressed 70s stereo excerpts live in `assets/*.mp3`.
