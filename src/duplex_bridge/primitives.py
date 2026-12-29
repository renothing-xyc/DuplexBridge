"""Self-contained scheduling, guardrail, word-boundary, and interrupt primitives.

Single canonical implementation shared by `duplex-bridge` and legacy callers
so benchmark metrics and the shipped package can never diverge.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Syllable-weighted word boundary estimation (fallback when TTS lacks timings)
# ---------------------------------------------------------------------------

def _syllable_weight(word: str) -> float:
    w = re.sub(r"[^a-zA-Z0-9]", "", word).lower()
    if not w:
        return 0.35
    if w.isdigit():
        return max(1.0, len(w) * 0.7)
    groups = re.findall(r"[aeiouy]+", w)
    cnt = max(1, len(groups))
    if w.endswith("e") and cnt > 1 and not w.endswith(("le", "ee")):
        cnt -= 1
    return float(cnt)


def word_boundary_at_ms(text: str, played_ms: float, total_duration_ms: float) -> Tuple[str, str, int, int]:
    """Return `(heard_prefix, unheard_suffix, heard_count, total_count)` at `played_ms`."""
    words = text.split()
    total = len(words)
    if total == 0:
        return "", "", 0, 0
    if played_ms <= 0.0:
        return "", text, 0, total
    if total_duration_ms <= 0.0 or played_ms >= total_duration_ms:
        return text, "", total, total
    weights = [_syllable_weight(w) for w in words]
    sum_w = sum(weights) or 1.0
    ratio = played_ms / total_duration_ms
    acc = 0.0
    heard_n = 0
    for w in weights:
        if (acc + 0.55 * w) / sum_w <= ratio:
            heard_n += 1
        acc += w
    return " ".join(words[:heard_n]), " ".join(words[heard_n:]), heard_n, total


# ---------------------------------------------------------------------------
# Hysteresis Watermark Backpressure Controller
# ---------------------------------------------------------------------------

@dataclass
class BackpressureAction:
    level: int
    speed_ratio: float
    silence_gap_ms: float
    should_compress: bool


class BackpressureController:
    """Three-level compress-first hysteresis controller: preserve 1.0x speed via concise mode first, escalate to 1.15x only on heavy backlog."""

    def __init__(
        self,
        l1_enter_ms: float = 1100.0,
        l2_enter_ms: float = 4500.0,
        hysteresis_ms: float = 450.0,
        rate_elevate_threshold: float = 0.12,
    ) -> None:
        self.l1_enter_ms = l1_enter_ms
        self.l2_enter_ms = l2_enter_ms
        self.l1_exit_ms = max(0.0, l1_enter_ms - hysteresis_ms)
        self.l2_exit_ms = max(self.l1_enter_ms, l2_enter_ms - hysteresis_ms)
        self.rate_elevate_threshold = rate_elevate_threshold
        self.level: int = 0
        self.level_transitions: int = 0

    def _action_for(self, level: int) -> BackpressureAction:
        if level >= 2:
            return BackpressureAction(level=2, speed_ratio=1.15, silence_gap_ms=120.0, should_compress=True)
        if level == 1:
            return BackpressureAction(level=1, speed_ratio=1.00, silence_gap_ms=140.0, should_compress=True)
        return BackpressureAction(level=0, speed_ratio=1.00, silence_gap_ms=260.0, should_compress=False)

    def current_action(self) -> BackpressureAction:
        return self._action_for(self.level)

    def decide(self, backlog_ms: float, backlog_rate: float) -> BackpressureAction:
        prev = self.level
        if prev == 0:
            if backlog_ms >= self.l2_enter_ms:
                self.level = 2
            elif backlog_ms >= self.l1_enter_ms or (backlog_ms >= self.l1_exit_ms and backlog_rate >= self.rate_elevate_threshold):
                self.level = 1
        elif prev == 1:
            if backlog_ms >= self.l2_enter_ms or (backlog_ms >= self.l2_exit_ms and backlog_rate >= self.rate_elevate_threshold):
                self.level = 2
            elif backlog_ms < self.l1_exit_ms and backlog_rate <= 0.0:
                self.level = 0
        else:
            if backlog_ms < self.l1_exit_ms and backlog_rate <= 0.0:
                self.level = 0
            elif backlog_ms < self.l2_exit_ms and backlog_rate <= 0.02:
                self.level = 1
        if self.level != prev:
            self.level_transitions += 1
        return self._action_for(self.level)


# ---------------------------------------------------------------------------
# Unified Structured Fact Guardrail (numeric, year, %, currency, 万/亿, negation, term)
# ---------------------------------------------------------------------------

_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}

_EN_NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_NEGATION_IGNORE = [
    "不是", "对不对", "是不是", "能不能", "会不会", "有没有", "好不好", "行不行", "要不要", "可不可以",
    "不过", "不仅", "不少", "不错", "不断", "不知", "不管", "不论", "不光是", "不用客气", "没什么",
    "没关系", "没问题", "没有问题", "不得不", "别人", "别的", "类别", "特别", "区别", "分别", "级别", "性别",
    "除了",
]
_STRICT_NEGATION_ZH = [
    "不能", "不得", "不可", "不含", "不包含", "不包括", "禁止", "拒绝", "取消", "无法",
    "不要", "别让", "别去", "别忘", "没有意义", "没有", "不会", "并非", "绝不", "不退", "不给",
    "不接受", "不承担", "不负责", "不满足", "不合法", "不低于", "不超过", "不再", "无须", "无需", "严禁",
]
_EN_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|none|nothing|neither|nor|cannot|can't|won't|wouldn't|shouldn't|couldn't|"
    r"don't|doesn't|didn't|isn't|aren't|wasn't|weren't|mustn't|hasn't|haven't|hadn't|needn't|shan't|"
    r"without|exclude|excluded|excluding|except|prohibit|prohibited|prohibits|forbid|forbids|"
    r"forbidden|ban|banned|illegal|invalid|unable|fail|failed|deny|denied|reject|rejected|cancel|"
    r"canceled|cancelled|unless|non-[a-z0-9]+|un[a-z]+able)\b",
    re.I,
)


def _normalize_text(text: str) -> str:
    """Normalize curly apostrophes and Unicode minus/dashes before currency or digits."""
    s = re.sub(r"[’‘ʼ]", "'", text or "")
    s = re.sub(r"[−–—](?=\s*(?:\$|€|¥|USD|EUR|RMB|CNY|\d))", "-", s, flags=re.I)
    return s


def _normalize_minus(text: str) -> str:
    return _normalize_text(text)


def _norm_num_key(val: float) -> str:
    """Exact decimal key (up to 6 fractional digits) — avoids `:g` rounding 50000.01/50000.02 collisions."""
    if abs(val) < 1e-12:
        return "0"
    s = f"{val:.6f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


# English signed/unsigned number + optional spoken minus/negative + currency prefix/suffix + multiplier/percent
_EN_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:(?P<sign>[-+]|\b(?:minus|negative)\s+)\s*(?P<pre1>(?:\$|€|¥|USD|EUR|RMB|CNY)\s*)?"
    r"|(?P<pre2>(?:\$|€|¥|USD|EUR|RMB|CNY)\s*)(?P<sign2>[-+]|\b(?:minus|negative)\s+)?\s*)?"
    r"(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(?P<mult>thousand|million|billion|[kmb](?!\w))?"
    r"\s*(?P<post>%|percent\b|percentage\b|dollars?\b|usd\b|euros?\b|eur\b|yuan\b|rmb\b|cny\b)?",
    re.I,
)


def has_incomplete_numeric_boundary(partial_src: str, full_src: str) -> bool:
    """Return True when `partial_src` ends mid-number relative to `full_src` (e.g. '支付5' vs '支付5000美元')."""
    p = (partial_src or "").rstrip()
    f = (full_src or "").strip()
    if not p or not f or not f.startswith(p) or len(f) <= len(p):
        return False
    prev_ch = p[-1]
    next_ch = f[len(p)]
    if prev_ch.isdigit() and (next_ch.isdigit() or next_ch in ".,万亿%％"):
        return True
    if prev_ch in ".,-+" and next_ch.isdigit():
        return True
    return False


def _canon_zh_currency(unit: str) -> str:
    u = (unit or "").strip().lower()
    if u in ("美元", "美金", "usd"):
        return "USD"
    if u in ("欧元", "eur"):
        return "EUR"
    if u in ("元", "人民币", "块", "cny", "rmb"):
        return "CNY"
    return ""


def _canon_en_currency(pre: str, post: str) -> str:
    for tok in ((pre or "").strip().lower(), (post or "").strip().lower()):
        if tok in ("$", "usd", "dollar", "dollars"):
            return "USD"
        if tok in ("€", "eur", "euro", "euros"):
            return "EUR"
        if tok in ("¥", "rmb", "cny", "yuan"):
            return "CNY"
    return ""


def _parse_simple_cn_number(s: str) -> Optional[float]:
    if not s:
        return None
    try:
        return float(s.replace(",", ""))
    except ValueError:
        pass
    if "亿" in s:
        left, _, right = s.partition("亿")
        lv = _parse_simple_cn_number(left) if left else 1.0
        rv = _parse_simple_cn_number(right) if right else 0.0
        if lv is None or rv is None:
            return None
        return lv * 1e8 + rv
    if "万" in s:
        left, _, right = s.partition("万")
        lv = _parse_simple_cn_number(left) if left else 1.0
        rv = _parse_simple_cn_number(right) if right else 0.0
        if lv is None or rv is None:
            return None
        return lv * 1e4 + rv
    total = 0
    num = 0
    seen = False
    for ch in s:
        if ch in _CN_DIGITS:
            num = _CN_DIGITS[ch]
            seen = True
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if not seen:
                num = 1
            total += num * unit
            num = 0
            seen = False
        else:
            return None
    return float(total + num)


@dataclass(frozen=True)
class PinnedSlot:
    kind: str  # "year" | "percent" | "number" | "negation" | "term"
    raw: str
    value: Optional[float] = None
    unit: str = ""          # "", "PCT", "YEAR", "CNY", "USD", "EUR"
    normalized: str = ""


def _extract_en_typed_numbers(text: str) -> List[Tuple[float, bool, str]]:
    """Return list of `(value, is_percent, currency_code)` extracted from English text."""
    norm_text = _normalize_minus(text or "")
    out: List[Tuple[float, bool, str]] = []
    for m in _EN_TOKEN_RE.finditer(norm_text):
        num_s = m.group("num")
        try:
            base = float(num_s.replace(",", ""))
        except ValueError:
            continue
        mult_s = (m.group("mult") or "").lower()
        mult = 1.0
        if mult_s in ("k", "thousand"):
            mult = 1e3
        elif mult_s in ("m", "million"):
            mult = 1e6
        elif mult_s in ("b", "billion"):
            mult = 1e9
        val = base * mult
        sign_s = (m.group("sign") or m.group("sign2") or "").strip().lower()
        if sign_s in ("-", "minus", "negative"):
            val = -val
        pre = (m.group("pre1") or m.group("pre2") or "").strip()
        post = m.group("post") or ""
        is_pct = post.lower() in ("%", "percent", "percentage")
        pre_cur = _canon_en_currency(pre, "")
        post_cur = _canon_en_currency("", post)
        if pre_cur and post_cur and pre_cur != post_cur:
            cur = "CONFLICT"
        else:
            cur = pre_cur or post_cur
        out.append((val, is_pct, cur))

    words = re.findall(r"[a-z]+", (text or "").lower())
    i = 0
    while i < len(words):
        w = words[i]
        if w in _EN_NUM_WORDS:
            v = _EN_NUM_WORDS[w]
            if i + 1 < len(words) and words[i + 1] in _EN_NUM_WORDS and v >= 20 and _EN_NUM_WORDS[words[i + 1]] < 10:
                v += _EN_NUM_WORDS[words[i + 1]]
                i += 1
            nxt = words[i + 1] if i + 1 < len(words) else ""
            is_pct = nxt in ("percent", "percentage")
            cur = _canon_en_currency("", nxt)
            out.append((float(v), is_pct, cur))
        i += 1
    return out


def extract_pinned_slots(
    src_zh: str,
    terms: Optional[List[str]] = None,
    *,
    bilingual_terms: Optional[dict[str, List[str]]] = None,
) -> List[PinnedSlot]:
    """Extract pinned numeric/year/percent/negation/term slots.

    Note on terminology enforcement for cross-lingual zh->en validation:
      - ASCII/Latin terms (e.g. ``"API"``, ``"SLA"``) are enforced verbatim via
        case-insensitive word-boundary matching.
      - Non-ASCII/CJK terms (e.g. ``"专利"``) are NOT expected to appear verbatim
        inside English output; pass ``bilingual_terms={"专利": ["patent", "patents"]}``
        to enforce target-language glosses instead.
    """
    slots: List[PinnedSlot] = []
    seen = set()
    zh = _normalize_minus(src_zh or "")
    zh_for_nums = zh

    # 1. Percentages (百分之十五, -5%, 15%, 12.5％)
    for m in re.finditer(r"([-+])?\s*百分之([零〇一二两三四五六七八九十百千万\d\.]+)", zh):
        raw = m.group(0).strip()
        v = _parse_simple_cn_number(m.group(2))
        if v is not None:
            if m.group(1) == "-":
                v = -v
            norm = _norm_num_key(v)
            if ("percent", norm, "PCT") not in seen:
                seen.add(("percent", norm, "PCT"))
                slots.append(PinnedSlot("percent", raw, value=v, unit="PCT", normalized=norm))
        zh_for_nums = zh_for_nums.replace(m.group(0), " ", 1)
    for m in re.finditer(r"(?<![A-Za-z0-9])(?P<sign>[-+])?\s*(?P<num>\d+(?:\.\d+)?)\s*[%％]", zh_for_nums):
        v = float(m.group("num"))
        if (m.group("sign") or "") == "-":
            v = -v
        norm = _norm_num_key(v)
        if ("percent", norm, "PCT") not in seen:
            seen.add(("percent", norm, "PCT"))
            slots.append(PinnedSlot("percent", m.group(0).strip(), value=v, unit="PCT", normalized=norm))
        zh_for_nums = zh_for_nums.replace(m.group(0), " ", 1)

    # 2. Years (2024年, 1998年, 二零零八年, 零八年)
    for m in re.finditer(r"((?:19|20)\d{2})\s*年", zh_for_nums):
        norm = m.group(1)
        if ("year", norm, "YEAR") not in seen:
            seen.add(("year", norm, "YEAR"))
            slots.append(PinnedSlot("year", m.group(0), value=float(norm), unit="YEAR", normalized=norm))
        zh_for_nums = zh_for_nums.replace(m.group(0), " ")
    for m in re.finditer(r"([零〇一二三四五六七八九]{4})\s*年", zh_for_nums):
        norm = "".join(str(_CN_DIGITS[c]) for c in m.group(1))
        if ("year", norm, "YEAR") not in seen:
            seen.add(("year", norm, "YEAR"))
            slots.append(PinnedSlot("year", m.group(0), value=float(norm), unit="YEAR", normalized=norm))
        zh_for_nums = zh_for_nums.replace(m.group(0), " ")
    for m in re.finditer(r"([零〇]\d|[零〇][一二三四五六七八九])\s*年", zh_for_nums):
        digits = "".join(str(_CN_DIGITS.get(c, c)) for c in m.group(1))
        norm = "20" + digits
        if ("year", norm, "YEAR") not in seen:
            seen.add(("year", norm, "YEAR"))
            slots.append(PinnedSlot("year", m.group(0), value=float(norm), unit="YEAR", normalized=norm))
        zh_for_nums = zh_for_nums.replace(m.group(0), " ")

    # Mask non-numeric idioms & ordinals
    zh_for_nums = re.sub(r"第[一二三四五六七八九十\d]+[个点条步项种名位次]?", " ", zh_for_nums)
    for idiom in ["十分", "千千万万", "万一", "一般", "一下", "一点", "一定", "一直", "一切", "一些", "各种", "二十年如一日"]:
        zh_for_nums = zh_for_nums.replace(idiom, " ")

    # 3. Signed/unsigned Arabic numbers with optional currency prefix/suffix and Chinese magnitude (万/亿)
    for m in re.finditer(
        r"(?<![A-Za-z0-9])(?P<sign>[-+])?\s*(?P<pre>(?:\$|€|¥|USD|EUR|RMB|CNY)\s*)?"
        r"(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?P<mag>万|亿)?\s*"
        r"(?P<unit>美元|美金|USD|欧元|EUR|人民币|元|块|CNY|RMB|倍)?",
        zh_for_nums,
        re.I,
    ):
        sign_s = (m.group("sign") or "").strip()
        pre_s = (m.group("pre") or "").strip()
        raw_num = m.group("num")
        mag_s = m.group("mag") or ""
        unit_s = m.group("unit") or ""
        try:
            val = float(raw_num.replace(",", ""))
        except ValueError:
            continue
        if mag_s == "万":
            val *= 1e4
        elif mag_s == "亿":
            val *= 1e8
        if sign_s == "-":
            val = -val
        cur = _canon_zh_currency(unit_s) or _canon_en_currency(pre_s, "")
        # Bare 4-digit year without currency/magnitude/sign
        if not sign_s and not mag_s and not cur and 1900 <= val <= 2100 and val == int(val):
            kind, unit = "year", "YEAR"
        else:
            kind, unit = "number", cur
        norm = _norm_num_key(val)
        key = (kind, norm, unit)
        if key not in seen:
            seen.add(key)
            slots.append(PinnedSlot(kind, m.group(0).strip(), value=val, unit=unit, normalized=norm))
        zh_for_nums = zh_for_nums.replace(m.group(0), " ", 1)

    # 4. Meaningful Chinese numerals with explicit measure/currency unit
    for m in re.finditer(
        r"([二两三四五六七八九十百千万亿][零〇一二两三四五六七八九十百千万亿]*)\s*(美元|美金|欧元|人民币|元|块|分|点|万|亿|月|日|天|小时|分钟|秒|件|倍|个|名|位|条|家)",
        zh_for_nums,
    ):
        raw_num, unit_s = m.group(1), m.group(2)
        v = _parse_simple_cn_number(raw_num + (unit_s if unit_s in ("万", "亿") else ""))
        if v is not None and v >= 2:
            cur = _canon_zh_currency(unit_s)
            norm = f"{v:g}"
            key = ("number", norm, cur)
            if key not in seen:
                seen.add(key)
                slots.append(PinnedSlot("number", m.group(0), value=v, unit=cur, normalized=norm))

    # 5. Strict Chinese negation cues
    cleaned_zh = zh
    for ign in _NEGATION_IGNORE:
        cleaned_zh = cleaned_zh.replace(ign, "")
    for cue in _STRICT_NEGATION_ZH:
        if cue in cleaned_zh:
            if ("negation", "NEG", "") not in seen:
                seen.add(("negation", "NEG", ""))
                slots.append(PinnedSlot("negation", cue, normalized="NEG"))
            break

    # 6. Pinned terms (ASCII verbatim; CJK only when mapped via bilingual_terms to avoid false cross-lingual blocks)
    bmap = bilingual_terms or {}
    for t in (terms or []):
        t_clean = (t or "").strip()
        if len(t_clean) < 2:
            continue
        is_ascii = all(ord(c) < 128 for c in t_clean)
        if not is_ascii and t_clean not in bmap:
            continue
        key = ("term", t_clean.lower(), "")
        if key not in seen:
            seen.add(key)
            norm = "|".join(bmap[t_clean]) if t_clean in bmap else t_clean.lower()
            slots.append(PinnedSlot("term", t_clean, normalized=norm))

    return slots


def _term_present(slot: PinnedSlot, cand_en: str) -> bool:
    if not cand_en:
        return False
    # If bilingual glosses were provided in `normalized` as "gloss1|gloss2", match any gloss
    candidates = [g.strip() for g in slot.normalized.split("|") if g.strip()] if ("|" in slot.normalized or not all(ord(c) < 128 for c in slot.raw)) else [slot.raw]
    for term in candidates:
        if all(ord(c) < 128 for c in term):
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", cand_en, re.I):
                return True
        elif term.lower() in cand_en.lower():
            return True
    return False


class FactGuardrail:
    """O(1) lightweight lexical/slot fast guardrail (NOT a complete NLI semantic prover).

    Intended as a zero-latency pre-playout sanity check against dropped numbers,
    years, `%`, `万`/`亿` magnitudes, USD/EUR/CNY mismatches, explicit negation cues,
    and ASCII / `bilingual_terms`-mapped terminology. For high-stakes semantic
    verification (e.g., operand swaps or cross-clause negation attachment), pair
    with a dedicated NLI / structured verifier.

    Scope note:
      - CNY (`元`) accepts bare numeric English values (e.g. "5,000") while rejecting
        explicit foreign currencies (`USD`, `EUR`).
      - Colloquial `"不是"` is excluded from strict negation cues to avoid conversational
        Chinese false positives (`"是不是"`, `"不是吗"`).
    """

    def check(self, slots: List[PinnedSlot], cand_en: str) -> Tuple[bool, List[PinnedSlot]]:
        txt = cand_en or ""
        if not txt.strip():
            return False, list(slots)
        if not slots:
            return True, []
        en_nums = _extract_en_typed_numbers(txt)
        has_neg = bool(_EN_NEGATION_RE.search(_normalize_text(txt)))

        missing: List[PinnedSlot] = []
        for s in slots:
            if s.kind == "term":
                if not _term_present(s, txt):
                    missing.append(s)
                continue
            if s.kind == "negation":
                if not has_neg:
                    missing.append(s)
                continue
            target = s.value if s.value is not None else float(s.normalized)
            # Currency, percent, and integer values require exact match (1e-4); never allow $5 drift on $5,000.01
            tol = 1e-4 if (s.unit in ("USD", "EUR", "CNY", "PCT") or abs(target - round(target)) < 1e-6) else 0.01
            if s.kind == "year":
                matched = any(abs(v - target) == 0.0 and not is_pct and not cur for v, is_pct, cur in en_nums)
            elif s.kind == "percent":
                matched = any(abs(v - target) <= tol and is_pct for v, is_pct, _ in en_nums)
            else:
                if s.unit == "USD":
                    matched = any(abs(v - target) <= tol and not is_pct and cur == "USD" for v, is_pct, cur in en_nums)
                elif s.unit == "EUR":
                    matched = any(abs(v - target) <= tol and not is_pct and cur == "EUR" for v, is_pct, cur in en_nums)
                elif s.unit == "CNY":
                    matched = any(abs(v - target) <= tol and not is_pct and cur in ("CNY", "") for v, is_pct, cur in en_nums)
                else:
                    matched = any(abs(v - target) <= tol for v, _, _ in en_nums)
            if not matched:
                missing.append(s)
        return (len(missing) == 0), missing


# ---------------------------------------------------------------------------
# Backchannel vs Substantive Interrupt Classifier
# ---------------------------------------------------------------------------

_BACKCHANNEL_ZH_EN = {
    "嗯", "嗯嗯", "啊", "哦", "噢", "好的", "好", "行", "对", "对对", "是的", "明白", "了解", "知道了", "没问题",
    "uh-huh", "uh huh", "uh", "huh", "mm-hmm", "mm hmm", "mmhmm", "mm", "hmm", "yeah", "yes", "yep",
    "right", "ok", "okay", "got it", "i see", "sure", "mhm",
}

_CRITICAL_MODIFIER_EN_RE = re.compile(
    r"\b(not|no|never|only|except|excluding|exclude|without|cannot|can't|won't|don't|doesn't|didn't|"
    r"shouldn't|couldn't|wouldn't|isn't|aren't|wasn't|weren't|mustn't|hasn't|haven't|hadn't|needn't|shan't|"
    r"unless|minimum|maximum|more|less|fewer|after|before|above|below|with|refund|balance|credit|fee|"
    r"shipping|tax|deadline|friday|monday|percent|%|usd|dollars?|\$\d+)\b|\d+",
    re.I,
)


def classify_interrupt(listener_utterance: str) -> str:
    """Distinguish Backchannel (DUCK) from substantive True Interrupt (PREEMPT)."""
    cleaned = re.sub(r"[\s,.!?;:，。！？；：…~—\-]+", " ", (listener_utterance or "").strip().lower()).strip()
    if not cleaned:
        return "IGNORE"
    if cleaned in _BACKCHANNEL_ZH_EN:
        return "DUCK"
    tokens = cleaned.split()
    if len(tokens) <= 2 and all(t in _BACKCHANNEL_ZH_EN for t in tokens):
        return "DUCK"
    compact = cleaned.replace(" ", "")
    if len(compact) <= 4 and all(c in "嗯啊哦噢好对是的行" for c in compact):
        return "DUCK"
    return "PREEMPT"


# ---------------------------------------------------------------------------
# Calibrated English TTS duration estimator (shared by adapters & benchmarks)
# ---------------------------------------------------------------------------

_BASE_SYLLABLES_PER_SEC = 4.1
_PUNCT_PAUSE_MS = {
    ",": 140,
    ";": 210,
    ":": 200,
    "—": 180,
    "-": 0,
    ".": 280,
    "?": 300,
    "!": 280,
    "…": 260,
}


def estimate_tts_duration_ms(
    text: str,
    speed_ratio: float = 1.0,
    include_startup_ms: bool = False,
) -> float:
    """Estimate spoken English audio duration in milliseconds (speed clamped to [1.0, 1.15])."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0.0
    speed = max(1.0, min(1.15, float(speed_ratio)))
    tokens = cleaned.split()
    syllables = sum(_syllable_weight(t) for t in tokens)
    if syllables == 0:
        return 0.0
    speech_ms = (syllables / _BASE_SYLLABLES_PER_SEC) * 1000.0
    pause_ms = sum(_PUNCT_PAUSE_MS.get(ch, 0) for ch in cleaned)
    total_ms = (speech_ms + pause_ms) / speed
    if include_startup_ms:
        total_ms += 180.0
    return round(total_ms, 1)
