"""Command-line entry point for DuplexBridge (`duplex-bridge verify | demo | bench`)."""

from __future__ import annotations

import argparse
import asyncio
import json

import numpy as np

from .audio_clock import TARGET_SR
from .live_engine import LiveAsyncRuntime


async def _cmd_demo() -> None:
    rt = LiveAsyncRuntime()

    async def fast(src: str) -> str:
        await asyncio.sleep(0.01)
        return "I can refund this order"

    async def slow_sidecar(src: str, draft: str) -> str:
        await asyncio.sleep(0.50)  # Simulates +500ms tail-spike slow model
        return "I can offer a full refund for this order right now (stale!)"

    async def asr_rev(src: str) -> tuple[str, float]:
        return ("I can refund only to platform balance, not bank card.", 0.02)

    res = await rt.process_speculative_turn(
        segment_id="demo-1",
        src_text="这个订单只能退到平台余额，不能退回银行卡。",
        fast_coro=fast,
        sidecar_coro=slow_sidecar,
        revision_coro=asr_rev,
        commit_budget_s=0.06,
    )
    print("=== Demo 1: Speculative Commit + Stalled Sidecar Cancellation ===")
    print(json.dumps(res.__dict__, ensure_ascii=False, indent=2))

    pcm = np.sin(2.0 * np.pi * 220.0 * np.arange(TARGET_SR * 2) / TARGET_SR).astype(np.float32) * 0.08

    async def next_turn(user_utt: str, constraint: str) -> str:
        return f"Hold on—{constraint.replace('[UNHEARD_CONSTRAINT]: ', '')}" if constraint else "Sure."

    bi = await rt.process_barge_in_and_next_turn(
        active_en_text="We offer a full refund, only to platform balance, not to your bank card.",
        active_pcm=pcm,
        listener_utterance="Awesome, refund to my bank card please!",
        next_turn_fn=next_turn,
        interrupt_at_ratio=0.40,
        pace_ratio=0.02,
    )
    print("\n=== Demo 2: Real asyncio Frame-Clock Barge-In & Active Compensation ===")
    print(json.dumps(bi.__dict__, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="duplex-bridge", description="DuplexBridge real-time scheduling & barge-in demo")
    parser.add_argument("command", nargs="?", default="demo", choices=["demo"], help="Action to execute (default: demo)")
    args = parser.parse_args()

    if args.command == "demo":
        asyncio.run(_cmd_demo())


if __name__ == "__main__":
    main()
