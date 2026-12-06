"""Deterministic, explainable groundedness checker for AI customer support answers."""

from __future__ import annotations

import re
from typing import Any

VALID_VERDICTS = ("supported", "partially_supported", "unsupported")

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "then",
        "else",
        "when",
        "while",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "onto",
        "to",
        "with",
        "within",
        "without",
        "about",
        "above",
        "below",
        "between",
        "during",
        "through",
        "throughout",
        "under",
        "over",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "they",
        "them",
        "their",
        "theirs",
        "we",
        "us",
        "our",
        "ours",
        "you",
        "your",
        "yours",
        "he",
        "she",
        "his",
        "her",
        "who",
        "which",
        "what",
        "where",
        "how",
        "also",
        "just",
        "very",
        "really",
        "such",
        "so",
        "than",
        "too",
        "per",
        "via",
    }
)

NEGATION_WORDS = frozenset(
    {
        "not",
        "no",
        "never",
        "none",
        "nothing",
        "neither",
        "nor",
        "cannot",
        "without",
    }
)

NEGATIVE_LEXICAL_MARKERS = frozenset(
    {
        "unavailable",
        "unable",
        "ineligible",
        "nonrefundable",
        "invalid",
        "prohibited",
        "forbidden",
        "disallowed",
        "excluded",
        "denied",
        "refused",
        "void",
    }
)

ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("available", "unavailable"),
    ("eligible", "ineligible"),
    ("refundable", "nonrefundable"),
    ("unused", "used"),
    ("unopened", "opened"),
    ("new", "used"),
    ("new", "refurbished"),
    ("free", "paid"),
    ("free", "charged"),
    ("full", "partial"),
    ("included", "excluded"),
    ("allowed", "prohibited"),
    ("allowed", "forbidden"),
    ("allowed", "disallowed"),
    ("permitted", "prohibited"),
    ("permitted", "forbidden"),
    ("always", "never"),
    ("before", "after"),
    ("minimum", "maximum"),
    ("domestic", "international"),
    ("digital", "physical"),
    ("active", "inactive"),
    ("valid", "invalid"),
)

ANTONYM_MAP: dict[str, set[str]] = {}
for _left, _right in ANTONYM_PAIRS:
    ANTONYM_MAP.setdefault(_left, set()).add(_right)
    ANTONYM_MAP.setdefault(_right, set()).add(_left)

# Restrictive qualifiers that should not be silently dropped or broadened to "all"/"any".
RESTRICTIVE_QUALIFIERS = frozenset(
    {
        "unused",
        "unopened",
        "original",
        "eligible",
        "defective",
        "damaged",
        "vip",
        "premium",
        "selected",
        "specific",
        "certain",
        "business",
    }
)

BROADENER_WORDS = frozenset({"all", "any", "every", "everyone", "everything", "always"})

PROMISE_WORDS = frozenset(
    {
        "guarantee",
        "guaranteed",
        "guarantees",
        "promise",
        "promised",
        "promises",
        "full",
        "free",
        "complimentary",
        "unlimited",
        "instant",
        "instantly",
        "immediately",
        "automatic",
        "automatically",
        "forever",
        "lifetime",
    }
)

CONTRACTIONS: tuple[tuple[str, str], ...] = (
    (r"\bcan't\b", "cannot"),
    (r"\bwon't\b", "will not"),
    (r"\bshan't\b", "shall not"),
    (r"\bain't\b", "is not"),
    (r"\bn't\b", " not"),
    (r"\bnon-refundable\b", "nonrefundable"),
)

NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "forty-five": "45",
    "fifty": "50",
    "sixty": "60",
    "ninety": "90",
    "hundred": "100",
}

DAYS_OF_WEEK = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}

CLAUSE_STARTER_VERBS = frozenset(
    {
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "are",
        "is",
        "was",
        "were",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "receive",
        "receives",
        "received",
        "get",
        "gets",
        "offer",
        "offers",
        "provide",
        "provides",
        "include",
        "includes",
        "require",
        "requires",
        "guarantee",
        "guarantees",
        "ensure",
        "ensures",
        "cover",
        "covers",
        "allow",
        "allows",
        "charge",
        "charges",
        "pay",
        "pays",
        "ship",
        "ships",
        "process",
        "processes",
        "issue",
        "issues",
        "send",
        "sends",
        "contact",
        "apply",
        "applies",
        "enjoy",
        "qualify",
        "qualifies",
        "keep",
        "keeps",
        "return",
        "returns",
        "replace",
        "replaces",
        "exchange",
        "exchanges",
        "cancel",
        "cancels",
        "handle",
        "handles",
        "operate",
        "operates",
        "support",
        "supports",
        "they",
        "it",
        "we",
        "you",
        "customers",
        "users",
        "orders",
        "refunds",
        "products",
        "items",
        "shipping",
        "returns",
        "there",
    }
)

TIME_UNIT_ALIASES = {
    "day": "day",
    "days": "day",
    "hour": "hour",
    "hours": "hour",
    "hr": "hour",
    "hrs": "hour",
    "week": "week",
    "weeks": "week",
    "month": "month",
    "months": "month",
    "year": "year",
    "years": "year",
    "minute": "minute",
    "minutes": "minute",
    "min": "minute",
    "mins": "minute",
    "am": "am",
    "pm": "pm",
    "percent": "%",
    "%": "%",
    "dollar": "$",
    "dollars": "$",
    "usd": "$",
}

_PROTECTED_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_TIME_DOT_RE = re.compile(r"\b([ap])\.m\.", re.IGNORECASE)
_CLAUSE_CONJUNCTION_RE = re.compile(
    r"(?:,\s*(?:and|but|yet|while)\s+|\s+(?:however|moreover|furthermore|additionally)\s+|;\s*)",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Lowercase text, expand contractions, and normalize number words and spacing."""
    normalized = text.lower().strip()
    normalized = _TIME_DOT_RE.sub(lambda m: f"{m.group(1).lower()}m", normalized)
    for pattern, replacement in CONTRACTIONS:
        normalized = re.sub(pattern, replacement, normalized)
    for word, digit in NUMBER_WORDS.items():
        normalized = re.sub(rf"\b{re.escape(word)}\b", digit, normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def stem_token(token: str) -> str:
    """Apply lightweight deterministic stemming for English plurals and common verbs."""
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("es") and len(token) > 4 and token[-3] in "sxz":
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")) and token not in DAYS_OF_WEEK:
        return token[:-1]
    return token


def tokenize(text: str, *, include_stopwords: bool = False) -> list[str]:
    """Extract normalized alphanumeric/percentage/currency tokens from text."""
    normalized = normalize_text(text)
    raw_tokens = re.findall(r"\$?\d+(?:\.\d+)?%?|[a-z]+", normalized)
    tokens: list[str] = []
    for tok in raw_tokens:
        if not include_stopwords and tok in STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


def content_stems(text: str) -> set[str]:
    """Return stemmed content tokens excluding stopwords and pure negation markers."""
    tokens = tokenize(text, include_stopwords=False)
    return {
        stem_token(tok)
        for tok in tokens
        if tok not in NEGATION_WORDS and not tok.isdigit()
    }


def split_sentences(text: str) -> list[str]:
    """Split text into sentences while preserving decimals and abbreviations."""
    if not text or not text.strip():
        return []
    protected = _PROTECTED_DOT_RE.sub("<DOT>", text.strip())
    protected = _TIME_DOT_RE.sub(lambda m: f"{m.group(1)}<DOT>m<DOT>", protected)
    raw_parts = re.split(r"(?<=[.!?])\s+|\n+", protected)
    sentences: list[str] = []
    for part in raw_parts:
        restored = part.replace("<DOT>", ".").strip()
        if restored:
            sentences.append(restored)
    return sentences


def _split_bare_and_clauses(sentence: str) -> list[str]:
    """Split a sentence on bare ' and ' only when the right side starts a new clause."""
    parts: list[str] = []
    remaining = sentence.strip()
    while True:
        split_done = False
        for match in re.finditer(r"\s+and\s+", remaining, flags=re.IGNORECASE):
            left = remaining[: match.start()].strip(" ,")
            right = remaining[match.end() :].strip()
            left_words = re.findall(r"[A-Za-z0-9']+", left)
            right_words = re.findall(r"[A-Za-z0-9']+", right)
            if len(left_words) < 3 or len(right_words) < 2:
                continue
            first_right = right_words[0].lower()
            if first_right in CLAUSE_STARTER_VERBS:
                parts.append(left)
                remaining = right
                split_done = True
                break
        if not split_done:
            break
    if remaining:
        parts.append(remaining)
    return parts


def split_claims(answer: str) -> list[str]:
    """Split an AI answer into individual verifiable claims."""
    claims: list[str] = []
    for sentence in split_sentences(answer):
        clean_sentence = sentence.strip()
        if not clean_sentence:
            continue
        punct_split = [
            chunk.strip(" ,;")
            for chunk in _CLAUSE_CONJUNCTION_RE.split(clean_sentence)
            if chunk.strip(" ,;")
        ]
        for chunk in punct_split:
            for subclaim in _split_bare_and_clauses(chunk):
                cleaned = subclaim.strip()
                if cleaned:
                    claims.append(cleaned)
    return claims


def extract_quantities(text: str) -> list[tuple[str, str]]:
    """Extract normalized (number, unit) pairs such as ('30', 'day') or ('9', 'am')."""
    normalized = normalize_text(text)
    quantities: list[tuple[str, str]] = []
    # Match optional currency + number + optional unit (skipping filler word like "business").
    pattern = re.compile(
        r"(\$)?(\d+(?:\.\d+)?)\s*(?:(business|calendar|working)\s+)?([a-z%]+)?"
    )
    for match in pattern.finditer(normalized):
        currency, number, qualifier, raw_unit = match.groups()
        unit = ""
        if currency:
            unit = "$"
        elif raw_unit and raw_unit in TIME_UNIT_ALIASES:
            unit = TIME_UNIT_ALIASES[raw_unit]
            if qualifier:
                unit = f"{qualifier}_{unit}"
        quantities.append((number, unit))
    return quantities


def extract_day_spans(text: str) -> list[tuple[int, int]]:
    """Extract day-of-week ranges (e.g. 'Monday to Friday' -> (0, 4)) and single days."""
    normalized = normalize_text(text)
    spans: list[tuple[int, int]] = []
    range_re = re.compile(
        r"\b(monday|mon|tuesday|tue|wednesday|wed|thursday|thu|friday|fri|saturday|sat|sunday|sun)"
        r"\s*(?:to|through|thru|-|–)\s*"
        r"(monday|mon|tuesday|tue|wednesday|wed|thursday|thu|friday|fri|saturday|sat|sunday|sun)\b"
    )
    covered_positions: set[int] = set()
    for match in range_re.finditer(normalized):
        start_day = DAYS_OF_WEEK[match.group(1)]
        end_day = DAYS_OF_WEEK[match.group(2)]
        spans.append((start_day, end_day))
        covered_positions.update(range(match.start(), match.end()))

    single_re = re.compile(
        r"\b(monday|mon|tuesday|tue|wednesday|wed|thursday|thu|friday|fri|saturday|sat|sunday|sun)\b"
    )
    for match in single_re.finditer(normalized):
        if match.start() in covered_positions:
            continue
        day_idx = DAYS_OF_WEEK[match.group(1)]
        spans.append((day_idx, day_idx))
    return spans


def extract_polarity(text: str) -> int:
    """Return -1 if text carries a negative polarity cue, else +1."""
    tokens = tokenize(text, include_stopwords=True)
    neg_count = sum(
        1 for tok in tokens if tok in NEGATION_WORDS or tok in NEGATIVE_LEXICAL_MARKERS
    )
    return -1 if neg_count % 2 == 1 else 1


def extract_bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    """Return adjacent stemmed token bigrams."""
    stemmed = [stem_token(t) for t in tokens if t not in NEGATION_WORDS]
    return set(zip(stemmed, stemmed[1:])) if len(stemmed) >= 2 else set()


def _score_candidate(claim: str, ref_sentence: str) -> float:
    """Compute a deterministic relevance score in [0.0, 1.0] between claim and sentence."""
    claim_stems = content_stems(claim)
    ref_stems = content_stems(ref_sentence)
    if not claim_stems or not ref_stems:
        return 0.0

    claim_coverage = len(claim_stems & ref_stems) / len(claim_stems)
    jaccard = len(claim_stems & ref_stems) / len(claim_stems | ref_stems)

    claim_bigrams = extract_bigrams(tokenize(claim, include_stopwords=False))
    ref_bigrams = extract_bigrams(tokenize(ref_sentence, include_stopwords=False))
    bigram_score = (
        len(claim_bigrams & ref_bigrams) / len(claim_bigrams) if claim_bigrams else 0.0
    )

    return round(0.65 * claim_coverage + 0.20 * jaccard + 0.15 * bigram_score, 4)


def _format_quantity(num: str, unit: str) -> str:
    """Format a normalized (number, unit) pair for readable explanations."""
    if unit == "$":
        return f"${num}"
    if unit == "%":
        return f"{num}%"
    if unit:
        return f"{num} {unit.replace('_', ' ')}"
    return num


def _check_quantity_conflict(
    claim_qty: list[tuple[str, str]], ref_qty: list[tuple[str, str]]
) -> str | None:
    """Return a conflict explanation if any claim quantity contradicts or lacks support."""
    if not claim_qty:
        return None

    ref_exact = set(ref_qty)
    ref_by_unit: dict[str, set[str]] = {}
    for num, unit in ref_qty:
        ref_by_unit.setdefault(unit, set()).add(num)
        if "_" in unit:
            base_unit = unit.split("_", 1)[1]
            ref_by_unit.setdefault(base_unit, set()).add(num)

    for num, unit in claim_qty:
        if (num, unit) in ref_exact:
            continue
        base_unit = unit.split("_", 1)[1] if "_" in unit else unit
        if (num, base_unit) in ref_exact:
            continue

        claim_label = _format_quantity(num, unit)
        # Check if reference has a different number for the same unit (contradiction).
        if unit in ref_by_unit:
            expected = ", ".join(_format_quantity(n, unit) for n in sorted(ref_by_unit[unit]))
            return (
                f"Contradicts reference quantity: claim states '{claim_label}', "
                f"whereas reference specifies '{expected}'."
            )
        if base_unit in ref_by_unit:
            expected = ", ".join(
                _format_quantity(n, base_unit) for n in sorted(ref_by_unit[base_unit])
            )
            return (
                f"Contradicts reference quantity: claim states '{claim_label}', "
                f"whereas reference specifies '{expected}'."
            )
        # Same bare number exists without matching unit? Only accept if claim unit is empty.
        if not unit and any(r_num == num for r_num, _ in ref_qty):
            continue

        return f"Claim states '{claim_label}', which is not verified in the reference."
    return None


def _check_day_conflict(
    claim_days: list[tuple[int, int]], ref_days: list[tuple[int, int]]
) -> str | None:
    """Check whether day-of-week ranges in the claim fit within the reference ranges."""
    if not claim_days:
        return None
    if not ref_days:
        return "Claim specifies days of the week not mentioned in the reference."

    ref_covered: set[int] = set()
    for start, end in ref_days:
        if start <= end:
            ref_covered.update(range(start, end + 1))
        else:
            ref_covered.update(range(start, 7))
            ref_covered.update(range(0, end + 1))

    for start, end in claim_days:
        needed = (
            set(range(start, end + 1))
            if start <= end
            else set(range(start, 7)) | set(range(0, end + 1))
        )
        if not needed.issubset(ref_covered):
            return "Claim specifies operating or applicable days outside the reference range."
    return None


def _find_antonym_conflict(claim_tokens: set[str], ref_tokens: set[str]) -> tuple[str, str] | None:
    """Detect direct opposite terms between claim and reference tokens."""
    for token in sorted(claim_tokens):
        opposites = ANTONYM_MAP.get(token)
        if not opposites:
            continue
        for opp in sorted(opposites):
            if opp in ref_tokens and opp not in claim_tokens:
                return token, opp
    return None


def _evaluate_claim(claim: str, ref_sentences: list[str]) -> dict[str, Any]:
    """Evaluate a single claim against all reference sentences."""
    if not ref_sentences:
        return {
            "claim": claim,
            "verdict": "unsupported",
            "evidence": None,
            "explanation": "Reference document is empty; claim cannot be verified.",
            "score": 0.0,
            "contradiction": False,
            "off_topic": True,
        }

    scored = [(_score_candidate(claim, ref), ref) for ref in ref_sentences]
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_ref = scored[0]

    claim_stems = content_stems(claim)
    ref_stems = content_stems(best_ref)
    shared_stems = claim_stems & ref_stems

    # Off-topic or completely unmentioned claim.
    if best_score < 0.20 or len(shared_stems) < 2:
        return {
            "claim": claim,
            "verdict": "unsupported",
            "evidence": None,
            "explanation": "No sufficient supporting evidence found in the reference.",
            "score": best_score,
            "contradiction": False,
            "off_topic": best_score < 0.15,
        }

    claim_raw_tokens = set(tokenize(claim, include_stopwords=True))
    ref_raw_tokens = set(tokenize(best_ref, include_stopwords=True))

    # 1. Negation polarity contradiction check.
    claim_polarity = extract_polarity(claim)
    ref_polarity = extract_polarity(best_ref)
    if claim_polarity != ref_polarity:
        return {
            "claim": claim,
            "verdict": "unsupported",
            "evidence": best_ref,
            "explanation": (
                "Contradicts reference negation: claim and reference have opposite polarity."
            ),
            "score": best_score,
            "contradiction": True,
            "off_topic": False,
        }

    # 2. Antonym / opposite-meaning check.
    antonym_hit = _find_antonym_conflict(claim_raw_tokens, ref_raw_tokens)
    if antonym_hit:
        claim_word, ref_word = antonym_hit
        return {
            "claim": claim,
            "verdict": "unsupported",
            "evidence": best_ref,
            "explanation": (
                f"Contradicts reference wording: claim uses '{claim_word}' "
                f"while reference specifies '{ref_word}'."
            ),
            "score": best_score,
            "contradiction": True,
            "off_topic": False,
        }

    # 3. Scope broadening check (e.g., reference requires 'unused', claim says 'all' or omits it).
    missing_qualifiers = sorted((RESTRICTIVE_QUALIFIERS & ref_raw_tokens) - claim_raw_tokens)
    added_broadeners = sorted((BROADENER_WORDS & claim_raw_tokens) - ref_raw_tokens)
    if added_broadeners and (missing_qualifiers or added_broadeners):
        broad = ", ".join(added_broadeners)
        return {
            "claim": claim,
            "verdict": "unsupported",
            "evidence": best_ref,
            "explanation": (
                f"Claim broadens policy scope using '{broad}' beyond what the reference states."
            ),
            "score": best_score,
            "contradiction": True,
            "off_topic": False,
        }

    # 4. Number and time-period comparison.
    claim_qty = extract_quantities(claim)
    ref_qty = extract_quantities(best_ref)
    qty_conflict = _check_quantity_conflict(claim_qty, ref_qty)
    if qty_conflict:
        return {
            "claim": claim,
            "verdict": "unsupported",
            "evidence": best_ref,
            "explanation": qty_conflict,
            "score": best_score,
            "contradiction": "Contradicts" in qty_conflict,
            "off_topic": False,
        }

    # Check 'free' in claim against a non-zero price in the reference.
    if "free" in claim_raw_tokens and any(
        unit == "$" and float(num) > 0 for num, unit in ref_qty
    ):
        return {
            "claim": claim,
            "verdict": "unsupported",
            "evidence": best_ref,
            "explanation": "Contradicts reference pricing: claim states 'free' while reference lists a fee.",
            "score": best_score,
            "contradiction": True,
            "off_topic": False,
        }

    # 5. Day-of-week range check.
    day_conflict = _check_day_conflict(
        extract_day_spans(claim), extract_day_spans(best_ref)
    )
    if day_conflict:
        return {
            "claim": claim,
            "verdict": "unsupported",
            "evidence": best_ref,
            "explanation": day_conflict,
            "score": best_score,
            "contradiction": True,
            "off_topic": False,
        }

    # 6. Unsupported promises / guarantees check.
    extra_promises = sorted((PROMISE_WORDS & claim_raw_tokens) - ref_raw_tokens)
    extra_stems = sorted(claim_stems - ref_stems)
    coverage = len(shared_stems) / len(claim_stems) if claim_stems else 0.0

    if extra_promises:
        promise_list = ", ".join(extra_promises)
        if coverage >= 0.55 and len(shared_stems) >= 3:
            return {
                "claim": claim,
                "verdict": "partially_supported",
                "evidence": best_ref,
                "explanation": (
                    f"Core details match the reference, but '{promise_list}' is an "
                    "unsupported promise or guarantee."
                ),
                "score": best_score,
                "contradiction": False,
                "off_topic": False,
            }
        return {
            "claim": claim,
            "verdict": "unsupported",
            "evidence": best_ref,
            "explanation": (
                f"Introduces unsupported promise or guarantee ('{promise_list}') "
                "not present in the reference."
            ),
            "score": best_score,
            "contradiction": False,
            "off_topic": False,
        }

    # 7. Omitted restrictive qualifier (e.g., dropping 'unused' from 'return unused products').
    if missing_qualifiers and coverage >= 0.70:
        qual_list = ", ".join(missing_qualifiers)
        return {
            "claim": claim,
            "verdict": "partially_supported",
            "evidence": best_ref,
            "explanation": (
                f"Matches core policy, but omits required condition(s): {qual_list}."
            ),
            "score": best_score,
            "contradiction": False,
            "off_topic": False,
        }

    # 8. Extra unverified content words attached to a matching sentence.
    if coverage >= 0.80 and len(extra_stems) <= 1:
        return {
            "claim": claim,
            "verdict": "supported",
            "evidence": best_ref,
            "explanation": "The claim matches the reference policy.",
            "score": best_score,
            "contradiction": False,
            "off_topic": False,
        }

    if coverage >= 0.55 and len(shared_stems) >= 3:
        extra_preview = ", ".join(extra_stems[:4])
        return {
            "claim": claim,
            "verdict": "partially_supported",
            "evidence": best_ref,
            "explanation": (
                "Part of the claim matches the reference, but unverified details remain "
                f"({extra_preview})."
            ),
            "score": best_score,
            "contradiction": False,
            "off_topic": False,
        }

    return {
        "claim": claim,
        "verdict": "unsupported",
        "evidence": None,
        "explanation": "Insufficient alignment with the reference document to verify the claim.",
        "score": best_score,
        "contradiction": False,
        "off_topic": False,
    }


def _find_missing_reference_facts(
    ref_sentences: list[str], answer_text: str
) -> list[str]:
    """Identify reference sentences that have very low coverage in the answer."""
    if not ref_sentences or not answer_text.strip():
        return list(ref_sentences)

    answer_stems = content_stems(answer_text)
    missing: list[str] = []
    for ref in ref_sentences:
        ref_stems = content_stems(ref)
        if not ref_stems:
            continue
        overlap = len(ref_stems & answer_stems) / len(ref_stems)
        if overlap < 0.35:
            missing.append(ref)
    return missing


def check_groundedness(reference: str, answer: str) -> dict[str, Any]:
    """Evaluate how well each claim in an AI answer is grounded in a reference policy.

    Args:
        reference: Ground-truth policy or reference document text.
        answer: AI-generated answer text to audit.

    Returns:
        A structured dictionary with ``overall_verdict``, ``claims``, and ``summary``.
    """
    ref_text = (reference or "").strip()
    ans_text = (answer or "").strip()

    ref_sentences = split_sentences(ref_text)
    claims_text = split_claims(ans_text)

    if not claims_text:
        return {
            "overall_verdict": "unsupported",
            "claims": [],
            "summary": {
                "total_claims": 0,
                "supported": 0,
                "partially_supported": 0,
                "unsupported": 0,
                "contradictions": 0,
                "off_topic": 0,
                "missing_reference_facts": ref_sentences,
                "note": "Answer is empty; no claims to verify.",
            },
        }

    evaluated = [_evaluate_claim(claim, ref_sentences) for claim in claims_text]

    verdicts = [item["verdict"] for item in evaluated]
    supported_count = verdicts.count("supported")
    partial_count = verdicts.count("partially_supported")
    unsupported_count = verdicts.count("unsupported")
    contradiction_count = sum(1 for item in evaluated if item["contradiction"])
    off_topic_count = sum(1 for item in evaluated if item["off_topic"])

    if supported_count == len(evaluated):
        overall = "supported"
    elif supported_count > 0 or partial_count > 0:
        overall = "partially_supported"
    else:
        overall = "unsupported"

    missing_facts = _find_missing_reference_facts(ref_sentences, ans_text)

    return {
        "overall_verdict": overall,
        "claims": evaluated,
        "summary": {
            "total_claims": len(evaluated),
            "supported": supported_count,
            "partially_supported": partial_count,
            "unsupported": unsupported_count,
            "contradictions": contradiction_count,
            "off_topic": off_topic_count,
            "missing_reference_facts": missing_facts,
        },
    }
