# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Linguistic prosody planner for Teacher Tempo slow speech.

Classifies words into content vs function classes, estimates syllable prominence,
and identifies natural syntactic/prosodic phrase boundaries where teachers pause
for English learners. Uses zero non-commercial external lexicons or weights.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np

# Curated closed-class English function words (articles, auxiliaries, prepositions,
# pronouns, conjunctions, particles) that native speakers barely stretch in clear speech.
FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the",
        "i", "me", "my", "mine", "you", "your", "yours", "he", "him", "his",
        "she", "her", "hers", "it", "its", "we", "us", "our", "ours",
        "they", "them", "their", "theirs", "this", "that", "these", "those",
        "am", "is", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "have", "has", "had",
        "will", "would", "shall", "should", "can", "could", "may", "might", "must",
        "in", "on", "at", "to", "for", "of", "with", "by", "from", "up", "about",
        "into", "over", "after", "under", "between", "through", "during", "before",
        "without", "within", "along", "across", "near", "around", "as", "than",
        "and", "or", "but", "nor", "so", "yet", "if", "while", "when", "where",
        "because", "although", "though", "until", "unless", "since", "whether",
        "who", "whom", "whose", "which", "what", "there", "here", "not", "no", "very",
    }
)

# Clause/phrase boundary markers where teachers naturally insert learner micro-pauses.
CLAUSE_STARTERS: frozenset[str] = frozenset(
    {
        "because", "although", "though", "while", "when", "where", "before", "after",
        "until", "unless", "since", "whereas", "whether", "which", "that", "who",
        "but", "yet", "and", "however", "therefore",
    }
)

PREP_BOUNDARY_HEADS: frozenset[str] = frozenset(
    {
        "during", "between", "through", "without", "across", "against", "toward",
        "towards", "behind", "beside", "around", "beneath", "beyond", "inside",
    }
)

CEFR_COMPLEXITY: dict[str, float] = {
    "A1": 0.0,
    "A2": 0.2,
    "B1": 0.45,
    "B2": 0.65,
    "C1": 0.85,
    "C2": 1.0,
}

_TOKEN_RE = re.compile(r"[A-Za-z0-9']+|[.,;:!?—-]")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)


@dataclass(frozen=True)
class WordToken:
    text: str
    clean: str
    is_function: bool
    syllables: int
    rel_start: float
    rel_end: float
    prominence: float
    trailing_punct: str


@dataclass(frozen=True)
class ProsodicBreak:
    rel_pos: float
    strength: float
    reason: str


@dataclass(frozen=True)
class ProsodyPlan:
    sentence: str
    cefr_level: str
    cefr_complexity: float
    tokens: tuple[WordToken, ...]
    breaks: tuple[ProsodicBreak, ...]
    total_syllables: int
    content_ratio: float
    punctuation_count: int


def count_syllables(word: str) -> int:
    """Estimate English syllable count from orthographic vowel clusters."""
    clean = re.sub(r"[^a-z]", "", word.lower())
    if not clean:
        return 1
    if len(clean) <= 3:
        return 1
    groups = _VOWEL_GROUP_RE.findall(clean)
    count = len(groups)
    if clean.endswith("e") and not clean.endswith(("le", "ye", "ee", "oe")) and count > 1:
        count -= 1
    if clean.endswith(("ed", "es")) and not clean.endswith(("ted", "ded", "ses", "zes", "ches", "shes")) and count > 1:
        count -= 1
    return max(1, count)


def plan_prosody(sentence: str, cefr_level: str = "B1") -> ProsodyPlan:
    """Build a deterministic linguistic prosody & break plan for a sentence."""
    cefr = (cefr_level or "B1").strip().upper()
    cefr_comp = CEFR_COMPLEXITY.get(cefr, 0.45)

    raw_items = _TOKEN_RE.findall(sentence or "")
    words_with_punct: list[tuple[str, str]] = []
    for item in raw_items:
        if re.match(r"^[.,;:!?—-]$", item):
            if words_with_punct:
                w, prev_p = words_with_punct[-1]
                words_with_punct[-1] = (w, prev_p + item)
        else:
            words_with_punct.append((item, ""))

    if not words_with_punct:
        return ProsodyPlan(
            sentence=sentence,
            cefr_level=cefr,
            cefr_complexity=cefr_comp,
            tokens=(),
            breaks=(),
            total_syllables=1,
            content_ratio=0.5,
            punctuation_count=0,
        )

    # Estimate relative time footprint per word (weighted by syllables + content status)
    weights: list[float] = []
    sylls_list: list[int] = []
    func_flags: list[bool] = []
    for w, _ in words_with_punct:
        clean = w.lower().strip("'")
        is_func = clean in FUNCTION_WORDS
        syl = count_syllables(clean)
        # Function words are spoken faster per syllable in natural English
        dur_w = syl * (0.72 if is_func else 1.08) + (0.15 if not is_func else 0.05)
        weights.append(dur_w)
        sylls_list.append(syl)
        func_flags.append(is_func)

    total_w = max(sum(weights), 1e-6)
    cum = 0.0
    tokens: list[WordToken] = []
    n_words = len(words_with_punct)
    for i, ((w, punct), dur_w, syl, is_func) in enumerate(
        zip(words_with_punct, weights, sylls_list, func_flags)
    ):
        start = cum / total_w
        cum += dur_w
        end = cum / total_w
        # Phrase-final lengthening + lexical prominence (longer content words get more weight)
        prom = 0.35 if is_func else min(1.0, 0.72 + 0.09 * min(syl, 4))
        if i == n_words - 1:
            prom = min(1.0, prom + 0.14)
        if any(c in punct for c in ",;:"):
            prom = min(1.0, prom + 0.10)
        tokens.append(
            WordToken(
                text=w,
                clean=w.lower().strip("'"),
                is_function=is_func,
                syllables=syl,
                rel_start=start,
                rel_end=end,
                prominence=prom,
                trailing_punct=punct,
            )
        )

    # Identify candidate interior prosodic breaks (strictly interior: 0.14 .. 0.86)
    breaks: list[ProsodicBreak] = []
    punct_count = 0
    for i in range(n_words - 1):
        tok = tokens[i]
        nxt = tokens[i + 1]
        pos = tok.rel_end
        if not (0.14 <= pos <= 0.86):
            continue

        if any(c in tok.trailing_punct for c in ",;:—"):
            punct_count += 1
            breaks.append(ProsodicBreak(rel_pos=pos, strength=1.0, reason=f"punct:{tok.trailing_punct}"))
        elif nxt.clean in CLAUSE_STARTERS and i >= 1 and (n_words - 1 - i) >= 2:
            breaks.append(ProsodicBreak(rel_pos=pos, strength=0.82, reason=f"clause:{nxt.clean}"))
        elif nxt.clean in PREP_BOUNDARY_HEADS and n_words >= 6 and i >= 2:
            breaks.append(ProsodicBreak(rel_pos=pos, strength=0.62, reason=f"prep:{nxt.clean}"))
        elif (not tok.is_function) and (not nxt.is_function) and tok.syllables >= 2 and n_words >= 7:
            breaks.append(ProsodicBreak(rel_pos=pos, strength=0.42, reason="content_boundary"))

    # For longer sentences (>= 7 words) with no explicit break, add a balanced midpoint phrase break
    if not breaks and n_words >= 6:
        mid_idx = max(1, min(n_words - 2, n_words // 2 - 1))
        # Prefer breaking right after a content word near the midpoint
        best_idx = mid_idx
        best_score = -1.0
        for cand in range(max(1, mid_idx - 1), min(n_words - 1, mid_idx + 2)):
            pos = tokens[cand].rel_end
            if not (0.25 <= pos <= 0.78):
                continue
            sc = (0.3 if not tokens[cand].is_function else 0.0) + (1.0 - abs(pos - 0.5))
            if sc > best_score:
                best_score = sc
                best_idx = cand
        pos = tokens[best_idx].rel_end
        if 0.18 <= pos <= 0.82:
            breaks.append(ProsodicBreak(rel_pos=pos, strength=0.58, reason="balanced_phrase_midpoint"))

    # Deduplicate breaks closer than 15% of sentence duration, keeping the stronger one
    breaks.sort(key=lambda b: b.rel_pos)
    merged: list[ProsodicBreak] = []
    for br in breaks:
        if merged and (br.rel_pos - merged[-1].rel_pos) < 0.16:
            if br.strength > merged[-1].strength:
                merged[-1] = br
        else:
            merged.append(br)

    # Keep top 3 strongest breaks (at most 1 per ~3.5 words)
    max_breaks = max(1, min(3, n_words // 4)) if n_words >= 5 else 0
    if len(merged) > max_breaks:
        top = sorted(merged, key=lambda b: b.strength, reverse=True)[:max_breaks]
        merged = sorted(top, key=lambda b: b.rel_pos)

    content_words = sum(1 for t in tokens if not t.is_function)
    return ProsodyPlan(
        sentence=sentence,
        cefr_level=cefr,
        cefr_complexity=cefr_comp,
        tokens=tuple(tokens),
        breaks=tuple(merged),
        total_syllables=max(1, sum(sylls_list)),
        content_ratio=content_words / float(n_words),
        punctuation_count=punct_count,
    )


def sample_linguistic_prominence(plan: ProsodyPlan, n_frames: int) -> np.ndarray:
    """Project word-level linguistic prominence onto a frame grid of length n_frames."""
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    if not plan.tokens:
        return np.full(n_frames, 0.7, dtype=np.float32)

    grid = (np.arange(n_frames, dtype=np.float32) + 0.5) / float(n_frames)
    prom = np.full(n_frames, 0.5, dtype=np.float32)
    for tok in plan.tokens:
        mask = (grid >= tok.rel_start) & (grid <= tok.rel_end)
        prom[mask] = tok.prominence

    # Smooth softly with a narrow Gaussian-like kernel so word transitions stay continuous
    if n_frames >= 5:
        kernel = np.array([0.12, 0.22, 0.32, 0.22, 0.12], dtype=np.float32)
        prom = np.convolve(np.pad(prom, 2, mode="edge"), kernel, mode="valid")
    return np.clip(prom, 0.2, 1.0).astype(np.float32)
