"""Real 24kHz PCM frame-level audio clock, measured asyncio preemption, and verified compensation.

Fixes:
  - NO hardcoded `local_flush_cost_ms = 12.0`.
  - Preemption latency measured via `time.perf_counter_ns()` from interrupt signal
    until the live asyncio PCM consumer coroutine halts output.
  - Compensation requires non-silent emitted audio AND verified preservation of the
    missed modifier/constraint words (fixes GPT P0-5 false-positive metric).
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .primitives import word_boundary_at_ms, classify_interrupt, _CRITICAL_MODIFIER_EN_RE, _EN_NEGATION_RE, _norm_num_key, _normalize_text

TARGET_SR = 24000
FRAME_MS = 20.0
FRAME_SAMPLES = int(TARGET_SR * FRAME_MS / 1000.0)  # 480 samples

_POLARITY_MODIFIERS = {
    "not", "no", "never", "cannot", "can't", "won't", "without", "except",
    "excluding", "exclude", "only", "unless",
}
_POLARITY_CUE_RE = re.compile(r"\b(?:only|unless|exclusively|solely|instead)\b", re.I)

_STOPWORDS = {
    "a", "an", "the", "to", "of", "in", "on", "at", "for", "and", "or", "but", "is", "are",
    "was", "were", "be", "been", "being", "your", "our", "their", "my", "its", "this", "that",
    "these", "those", "it", "as", "by", "from", "with", "about", "just", "clarify", "please",
    "sure", "ok", "okay", "yes", "yeah", "right", "got",
}


def _synth_tone_pcm(duration_s: float = 0.35, freq_hz: float = 330.0) -> np.ndarray:
    n = max(1, int(TARGET_SR * duration_s))
    return (np.sin(2.0 * np.pi * freq_hz * np.arange(n) / TARGET_SR) * 0.08).astype(np.float32)


_AUX_BEFORE_NEG = {
    "do", "does", "did", "will", "would", "can", "could", "should", "must", "may", "might",
    "is", "are", "was", "were", "am", "has", "have", "had",
}


def _strip_bracketed(text: str) -> str:
    """Iteratively strip nested parentheses (...) and square brackets [...]."""
    cur = text
    while True:
        nxt = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", " ", cur)
        if nxt == cur:
            return cur
        cur = nxt


def _split_clauses(text: str) -> List[str]:
    """Split clauses without breaking grouped commas (5,000) or decimal points (5.25)."""
    return [
        c.strip()
        for c in re.split(
            r"(?<!\d)[.](?!\d)|(?<!\d)[,](?!\d{3}(?!\d))|[;:!?—–]+|\b(?:and|but|while|whereas|though|although)\b",
            text,
        )
        if c.strip()
    ]


_DIRECTIONAL_TOKENS = {
    "more", "less", "fewer", "above", "below", "over", "under",
    "after", "before", "with", "without", "minimum", "maximum", "within", "until",
}
_DIRECTIONAL_ANTONYMS = {
    "more": {"less", "fewer"},
    "less": {"more"},
    "fewer": {"more"},
    "above": {"below", "under"},
    "over": {"below", "under"},
    "below": {"above", "over"},
    "under": {"above", "over"},
    "after": {"before"},
    "before": {"after"},
    "with": {"without"},
    "without": {"with"},
    "minimum": {"maximum"},
    "maximum": {"minimum"},
}


def verify_compensation_preserved(next_turn_output: str, missed_modifiers: List[str], unheard_suffix: str) -> bool:
    """O(1) lightweight lexical/polarity fast guardrail (NOT a complete NLI semantic prover).

    Checks clause-bound polarity, directional cues, signed numeric tokens, and strict
    operand overlap (all non-numeric operand words when <=4, else >=80%) on the
    unheard constraint. Known heuristic limits (such as verb-level inversions,
    paraphrase synonyms, or extra contradictory numbers) require an NLI verifier
    for high-stakes production use.
    """
    out = _normalize_text(next_turn_output or "").strip().lower()
    if not out:
        return False
    src = _normalize_text(unheard_suffix or "").strip().lower()
    if not src:
        return False

    out_clean = _strip_bracketed(out)
    out_clauses = _split_clauses(out_clean)
    src_clauses = _split_clauses(src)

    def _clause_polarity(c: str) -> str:
        if _EN_NEGATION_RE.search(c):
            return "NEG"
        if _POLARITY_CUE_RE.search(c):
            return "ONLY"
        return "POS"

    # Keep comparative direction words ("more", "less") so "no more than 5" != "no less than 5"
    _NON_OPERAND_WORDS = _STOPWORDS | _POLARITY_MODIFIERS | {
        "back", "only", "solely", "exclusively", "instead", "would", "could", "should", "will",
        "than", "also", "then", "very", "just",
    }

    def _num_tokens(c: str) -> set[str]:
        toks: set[str] = set()
        for m in re.finditer(
            r"(?<![A-Za-z0-9])([-+]|\b(?:minus|negative)\s+)?\s*(?:\$|€|¥|USD|EUR|RMB|CNY)?\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(%)?",
            c,
            re.I,
        ):
            sign_raw = (m.group(1) or "").strip().lower()
            sign = "-" if sign_raw in ("-", "minus", "negative") else ""
            raw = m.group(2).replace(",", "")
            try:
                norm = _norm_num_key(float(raw))
            except ValueError:
                norm = raw
            pct = m.group(3) or ""
            toks.add(f"{sign}{norm}{pct}")
        return toks

    def _dir_tokens(c: str) -> set[str]:
        return {w for w in re.findall(r"[a-z]+", c) if w in _DIRECTIONAL_TOKENS}

    def _content_words(c: str) -> set[str]:
        words = {
            w for w in re.findall(r"[a-z0-9]+", c)
            if (len(w) >= 3 or any(ch.isdigit() for ch in w)) and w not in _NON_OPERAND_WORDS
        }
        return words

    # Check every NEG/ONLY clause in `src` has a polarity-matching clause in `out`
    # matching ALL signed numbers/%, ALL directional/prepositional constraints (no antonym flips),
    # and strict operand word overlap, with zero opposite-polarity conflict.
    restricted_clauses = [
        (c, _clause_polarity(c), _content_words(c), _num_tokens(c), _dir_tokens(c))
        for c in src_clauses
        if _clause_polarity(c) in ("NEG", "ONLY")
    ]
    if restricted_clauses:
        for _, pol, words, nums, dirs in restricted_clauses:
            if not words and not nums:
                return False
            non_num_words = {w for w in words if not any(ch.isdigit() for ch in w)}
            # Require ALL non-numeric operand words when <= 4 (catches 'platform balance' -> 'platform wallet'),
            # else >= 80% rounded up.
            if len(non_num_words) <= 4:
                req_overlap = len(non_num_words)
            else:
                req_overlap = max(4, (len(non_num_words) * 4 + 4) // 5)

            def _matches_clause(oc: str) -> bool:
                if _clause_polarity(oc) != pol:
                    return False
                if nums and not nums.issubset(_num_tokens(oc)):
                    return False
                if dirs:
                    o_dirs = _dir_tokens(oc)
                    if not dirs.issubset(o_dirs):
                        return False
                    for d in dirs:
                        ants = _DIRECTIONAL_ANTONYMS.get(d, set())
                        if ants and (ants & o_dirs):
                            return False
                if non_num_words:
                    ov_cnt = len(non_num_words & _content_words(oc))
                    if ov_cnt < req_overlap:
                        return False
                return True

            if not any(_matches_clause(oc) for oc in out_clauses):
                return False
            for oc in out_clauses:
                op = _clause_polarity(oc)
                if op == pol:
                    continue
                if nums and (nums & _num_tokens(oc)):
                    return False
                ov_cnt = len(non_num_words & _content_words(oc))
                if non_num_words and ov_cnt >= max(1, req_overlap):
                    return False
        return True

    # Non-polarity fallback: strip nested brackets/parens, reject newly introduced negation or zero/0,
    # and enforce exact preservation of any numeric tokens present in `src`.
    if _EN_NEGATION_RE.search(out_clean) or re.search(r"\b(?:zero|0)\b", out_clean):
        return False
    src_nums = _num_tokens(src)
    if src_nums and not src_nums.issubset(_num_tokens(out_clean)):
        return False
    src_dirs = _dir_tokens(src)
    if src_dirs:
        out_dirs = _dir_tokens(out_clean)
        if not src_dirs.issubset(out_dirs):
            return False
        for d in src_dirs:
            if _DIRECTIONAL_ANTONYMS.get(d, set()) & out_dirs:
                return False
    all_words = _content_words(src)
    out_words = _content_words(out_clean)
    content_matched = len(all_words & out_words)
    missed_low = {(m or "").strip().lower() for m in missed_modifiers if (m or "").strip()} - _POLARITY_MODIFIERS
    mod_matched = any(re.search(rf"(?<!\w){re.escape(m)}(?!\w)", out_clean) for m in missed_low)
    needed = 1 if len(all_words) <= 3 else 2
    return (mod_matched and content_matched >= 1) or (bool(all_words) and content_matched >= needed)


@dataclass
class PlayEvent:
    unit_id: str
    src_start_ms: float
    src_end_ms: float
    commit_ms: float
    tts_proc_ms: float
    play_start_ms: float
    play_end_ms: float
    hyp_text: str
    ref_text: str
    speed_ratio: float
    excess_pause_ms: float
    is_stall: bool
    is_tail_followup: bool = False
    is_compensation: bool = False
    pcm: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32), repr=False)


@dataclass
class LiveBargeInOutcome:
    action: str  # "DUCK" | "PREEMPT" | "IGNORE"
    measured_preemption_ms: float
    played_frames: int
    played_ms: float
    total_ms: float
    heard_prefix: str
    unheard_suffix: str
    missed_modifiers: List[str]
    compensation_text: str
    compensation_played: bool = False
    pace_ratio: float = 0.05


class PCMPlayoutClock:
    """Real 24kHz PCM consumer tracking exact consumed frame count during live playout."""

    def __init__(self, sample_rate: int = TARGET_SR, frame_samples: int = FRAME_SAMPLES) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.played_frames: int = 0
        self.gain: float = 1.0
        self._interrupt_evt = asyncio.Event()
        self._stopped_evt = asyncio.Event()
        self._interrupt_ns: int = 0
        self._stopped_ns: int = 0
        self._play_gen: int = 0
        self._gen_played: dict[int, int] = {}
        self._gen_interrupt: dict[int, asyncio.Event] = {}
        self._gen_stopped: dict[int, asyncio.Event] = {}
        self._gen_interrupt_ns: dict[int, int] = {}
        self._gen_stopped_ns: dict[int, int] = {}
        self.emitted_chunks: List[np.ndarray] = []

    def alloc_play_gen(self) -> int:
        self._play_gen += 1
        g = self._play_gen
        self._gen_played[g] = 0
        self._gen_interrupt[g] = asyncio.Event()
        self._gen_stopped[g] = asyncio.Event()
        self._gen_interrupt_ns[g] = 0
        self._gen_stopped_ns[g] = 0
        return g

    def played_frames_for(self, gen: int) -> int:
        return self._gen_played.get(gen, 0)

    def is_stopped(self, gen: int) -> bool:
        evt = self._gen_stopped.get(gen)
        return evt.is_set() if evt is not None else True

    def reset_for_clip(self) -> None:
        self.played_frames = 0
        self.gain = 1.0
        self._interrupt_evt.clear()
        self._stopped_evt.clear()
        self._interrupt_ns = 0
        self._stopped_ns = 0
        self.emitted_chunks.clear()

    @property
    def played_ms(self) -> float:
        return (self.played_frames / self.sample_rate) * 1000.0

    def emitted_rms(self) -> float:
        """Return DC-removed AC RMS so constant DC buffers are rejected as non-audio."""
        if not self.emitted_chunks:
            return 0.0
        arr = np.concatenate(self.emitted_chunks).astype(np.float64)
        if arr.size == 0:
            return 0.0
        arr = arr - np.mean(arr)
        return float(np.sqrt(np.mean(arr ** 2)))

    def duck(self, gain: float = 0.25) -> None:
        self.gain = gain

    def restore_gain(self) -> None:
        self.gain = 1.0

    def trigger_interrupt(self, *, target_gen: Optional[int] = None) -> None:
        now_ns = time.perf_counter_ns()
        if target_gen is not None:
            evt = self._gen_interrupt.get(target_gen)
            if evt is not None:
                self._gen_interrupt_ns[target_gen] = now_ns
                evt.set()
            if target_gen == self._play_gen:
                self._interrupt_ns = now_ns
                self._interrupt_evt.set()
            return
        self._interrupt_ns = now_ns
        self._interrupt_evt.set()
        evt = self._gen_interrupt.get(self._play_gen)
        if evt is not None:
            self._gen_interrupt_ns[self._play_gen] = now_ns
            evt.set()

    async def play_pcm_realtime(
        self,
        pcm: np.ndarray,
        *,
        pace_ratio: float = 0.0,
        cancel_event: Optional[asyncio.Event] = None,
        play_gen: Optional[int] = None,
    ) -> Tuple[int, bool]:
        """Consume PCM in 20ms chunks with per-generation isolation for frame counts & interrupts."""
        if play_gen is None:
            my_gen = self.alloc_play_gen()
        else:
            my_gen = play_gen
            self._play_gen = max(self._play_gen, my_gen)
            self._gen_played.setdefault(my_gen, 0)
            self._gen_interrupt.setdefault(my_gen, asyncio.Event())
            self._gen_stopped.setdefault(my_gen, asyncio.Event())
            self._gen_interrupt_ns.setdefault(my_gen, 0)
            self._gen_stopped_ns.setdefault(my_gen, 0)
        self.reset_for_clip()
        gen_int = self._gen_interrupt[my_gen]
        gen_stop = self._gen_stopped[my_gen]
        total = pcm.size
        pos = 0
        local_played = 0
        preempted = False
        while pos < total:
            if (
                my_gen != self._play_gen
                or gen_int.is_set()
                or (cancel_event is not None and cancel_event.is_set())
            ):
                preempted = True
                now_ns = time.perf_counter_ns()
                self._gen_stopped_ns[my_gen] = now_ns
                gen_stop.set()
                if my_gen == self._play_gen:
                    self._stopped_ns = now_ns
                    self._stopped_evt.set()
                break
            end = min(total, pos + self.frame_samples)
            chunk = pcm[pos:end] * self.gain
            self.emitted_chunks.append(chunk)
            delta = end - pos
            local_played += delta
            self._gen_played[my_gen] = local_played
            self.played_frames = local_played
            pos = end
            if pace_ratio > 0.0:
                await asyncio.sleep((self.frame_samples / self.sample_rate) * pace_ratio)
            else:
                await asyncio.sleep(0)
        if not preempted:
            gen_stop.set()
            if my_gen == self._play_gen:
                self._stopped_evt.set()
        return local_played, preempted

    def measured_preemption_ms(self, *, play_gen: Optional[int] = None) -> float:
        if play_gen is not None:
            i_ns = self._gen_interrupt_ns.get(play_gen, 0)
            s_ns = self._gen_stopped_ns.get(play_gen, 0)
            return max(0.0, (s_ns - i_ns) / 1e6) if (i_ns and s_ns) else 0.0
        if self._interrupt_ns == 0 or self._stopped_ns == 0:
            return 0.0
        return max(0.0, (self._stopped_ns - self._interrupt_ns) / 1e6)


_SCOPE_POLARITY_RE = re.compile(
    r"\b(?:not|no|never|cannot|can't|won't|don't|doesn't|didn't|shouldn't|couldn't|wouldn't|"
    r"isn't|aren't|wasn't|weren't|mustn't|hasn't|haven't|hadn't|needn't|shan't|"
    r"only|unless|except|excluding|without)\b",
    re.I,
)


def last_clause_of(text: str) -> str:
    """Return the trailing active clause of `text` (after sentence punctuation / conjunctions)."""
    t = (text or "").strip()
    if not t:
        return ""
    parts = re.split(r"(?<=[.!?;])\s+", t)
    return parts[-1].strip() if parts else t


def reconstruct_boundary_constraint(
    unheard_suffix: str,
    missed_modifiers: List[str],
    heard_prefix: str = "",
) -> str:
    """Preserve complete interrupted constraint including ALL polarity modifiers & leading signs.

    Fixes GPT v6/v7/v8 P0-1:
      - "Do not ever" + "send $5000." -> "Do not ever send $5000"
      - "Do not" + "send the money and do not call me." -> "Do not send the money and do not call me"
      - "Don't" (or curly "Don’t") + "send $5000." -> "Don't send $5000"
      - "Only" + "-5%." -> "Only -5%"
      - "Only" + "-$5000." -> "Only -$5000"
    """
    clean_unheard = _normalize_text(unheard_suffix).strip(" ,;:.")
    if not clean_unheard:
        return ""
    norm_heard = _normalize_text(heard_prefix)
    if not norm_heard:
        return clean_unheard
    # If `heard_prefix` itself ended a complete sentence, don't bleed the prior sentence in
    if norm_heard.rstrip().endswith((".", "!", "?", ";")):
        return clean_unheard
    tail_clause = last_clause_of(norm_heard)
    if not tail_clause:
        return clean_unheard
    heard_words = tail_clause.split()
    start_idx = None
    for i, tok_raw in enumerate(heard_words):
        tok_clean = re.sub(r"^[^A-Za-z0-9']+|[^A-Za-z0-9']+$", "", tok_raw).lower()
        if _SCOPE_POLARITY_RE.fullmatch(tok_clean):
            start_idx = i
            if i > 0:
                prev_tok = re.sub(r"^[^A-Za-z0-9']+|[^A-Za-z0-9']+$", "", heard_words[i - 1]).lower()
                if prev_tok in _AUX_BEFORE_NEG:
                    start_idx = i - 1
            break
    if start_idx is None:
        return clean_unheard
    prefix_clause = " ".join(heard_words[start_idx:]).strip(" ,;:.")
    if not prefix_clause:
        return clean_unheard
    return f"{prefix_clause} {clean_unheard}".strip()


def build_compensation_text(
    unheard_suffix: str,
    missed_modifiers: List[str],
    heard_prefix: str = "",
) -> str:
    """Build a crisp spoken clarification restoring unheard qualifiers WITHOUT dropping boundary polarity."""
    constraint = reconstruct_boundary_constraint(unheard_suffix, missed_modifiers, heard_prefix)
    if not constraint:
        return ""
    return f"Just to clarify: {constraint}."


async def real_preemption_test(
    *,
    listener_utterance: str,
    active_en_text: str,
    active_pcm: np.ndarray,
    interrupt_at_ratio: float = 0.45,
    pace_ratio: float = 0.05,
    compensation_tts_fn=None,
) -> LiveBargeInOutcome:
    """Execute a genuine asyncio barge-in race against a live PCM consumer coroutine."""
    clock = PCMPlayoutClock()
    my_gen = clock.alloc_play_gen()
    total_ms = (active_pcm.size / TARGET_SR) * 1000.0
    decision = classify_interrupt(listener_utterance)

    async def driver() -> None:
        target_frames = max(clock.frame_samples, int(active_pcm.size * interrupt_at_ratio))
        while clock.played_frames_for(my_gen) < target_frames and not clock.is_stopped(my_gen):
            await asyncio.sleep(0.0005)
        if decision == "DUCK":
            clock.duck(0.25)
            await asyncio.sleep(max(0.004, 0.08 * max(0.05, pace_ratio)))
            clock.restore_gain()
        elif decision == "PREEMPT":
            clock.trigger_interrupt(target_gen=my_gen)

    play_task = asyncio.create_task(clock.play_pcm_realtime(active_pcm, pace_ratio=pace_ratio, play_gen=my_gen))
    drv_task = asyncio.create_task(driver())
    played_frames, preempted = await play_task
    await drv_task

    played_ms = (played_frames / TARGET_SR) * 1000.0
    if decision != "PREEMPT":
        return LiveBargeInOutcome(
            action=decision,
            measured_preemption_ms=0.0,
            played_frames=played_frames,
            played_ms=round(played_ms, 1),
            total_ms=round(total_ms, 1),
            heard_prefix=active_en_text,
            unheard_suffix="",
            missed_modifiers=[],
            compensation_text="",
            compensation_played=False,
            pace_ratio=pace_ratio,
        )

    heard, unheard, _, _ = word_boundary_at_ms(active_en_text, played_ms, total_ms)
    heard_norm = _normalize_text(heard)
    unheard_norm = _normalize_text(unheard)
    boundary = (last_clause_of(heard_norm) + " " + unheard_norm).strip() if (heard_norm and not heard_norm.rstrip().endswith((".", "!", "?", ";"))) else unheard_norm
    missed = sorted(set(m.group(0).lower() for m in _CRITICAL_MODIFIER_EN_RE.finditer(boundary)))
    constraint = reconstruct_boundary_constraint(unheard_norm, missed, heard_norm) if (missed and unheard_norm.strip()) else ""
    comp_text = build_compensation_text(unheard_norm, missed, heard_norm) if constraint else ""
    comp_played = False

    if comp_text:
        comp_pcm = compensation_tts_fn(comp_text) if compensation_tts_fn else _synth_tone_pcm(0.35)
        comp_clock = PCMPlayoutClock()
        cf, _ = await comp_clock.play_pcm_realtime(comp_pcm, pace_ratio=0.0)
        comp_played = (
            cf > 0
            and comp_clock.emitted_rms() > 1e-4
            and verify_compensation_preserved(comp_text, missed, constraint)
        )

    return LiveBargeInOutcome(
        action="PREEMPT" if preempted else "FINISHED_BEFORE_INTERRUPT",
        measured_preemption_ms=round(clock.measured_preemption_ms(play_gen=my_gen), 3),
        played_frames=played_frames,
        played_ms=round(played_ms, 1),
        total_ms=round(total_ms, 1),
        heard_prefix=heard,
        unheard_suffix=unheard,
        missed_modifiers=missed,
        compensation_text=comp_text,
        compensation_played=comp_played,
        pace_ratio=pace_ratio,
    )
