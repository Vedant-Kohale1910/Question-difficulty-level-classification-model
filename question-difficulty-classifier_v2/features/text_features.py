"""
features/text_features.py
=========================
Linguistic / semantic signal extractors that operate on raw question text:
Bloom's-taxonomy cognitive level, technical-jargon density and difficulty
keyword signals.  These are pure-Python and dependency-free so they always
work, even when the optional NLP libraries are unavailable.
"""
from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Bloom's taxonomy keyword mapping (cognitive complexity 1..6)
# ---------------------------------------------------------------------------
BLOOM_KEYWORDS = {
    1: ["define", "list", "name", "recall", "identify", "state", "what is",
        "which", "label", "select"],
    2: ["explain", "describe", "summarize", "interpret", "classify",
        "discuss", "outline", "illustrate"],
    3: ["apply", "implement", "solve", "demonstrate", "use", "calculate",
        "compute", "execute", "modify"],
    4: ["analyze", "compare", "contrast", "differentiate", "examine",
        "debug", "distinguish", "investigate"],
    5: ["evaluate", "justify", "critique", "assess", "argue", "recommend",
        "validate", "prioritize"],
    6: ["design", "create", "construct", "develop", "formulate", "optimize",
        "architect", "refactor", "build"],
}

# Difficulty-signalling keywords (presence pushes difficulty up).
DIFFICULTY_KEYWORDS = [
    "optimize", "optimization", "design pattern", "complexity", "trade-off",
    "tradeoff", "scalability", "concurrency", "thread", "asynchronous",
    "distributed", "architecture", "performance", "edge case", "race condition",
    "deadlock", "big-o", "time complexity", "space complexity", "refactor",
    "memory leak", "bottleneck", "throughput", "latency", "consistency",
    "idempotent", "normalization", "regularization", "gradient", "overfitting",
]

# Generic technical-jargon vocabulary used for jargon density.
TECH_JARGON = set("""
algorithm api array async authentication authorization backend bandwidth
binary boolean buffer cache callback class cluster compiler component
concurrency container cookie database deadlock dependency deployment
docker encryption endpoint entropy enumeration exception framework function
gradient hash heap hook http https index inheritance instance integer
interface iteration json kernel kubernetes lambda latency library linkedlist
loop matrix metadata method microservice middleware module mutex namespace
node normalization object orm overfitting parameter pipeline pointer
polymorphism protocol proxy query queue recursion regression regularization
repository runtime schema serialization session socket stack syntax tensor
thread token transaction tuple variable vector virtualization
""".split())

_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z\-]+")


def bloom_level(text: str) -> int:
    """Return the highest Bloom's-taxonomy level whose keywords appear.

    Higher cognitive verbs (design/optimize) dominate lower ones, matching the
    intuition that "design an optimized cache" is more demanding than "define
    a cache".  Defaults to level 1 when nothing matches.
    """
    t = text.lower()
    level = 1
    for lvl, keywords in BLOOM_KEYWORDS.items():
        if any(kw in t for kw in keywords):
            level = max(level, lvl)
    return level


def difficulty_keyword_count(text: str) -> int:
    """Count occurrences of difficulty-signalling keywords/phrases."""
    t = text.lower()
    return sum(t.count(kw) for kw in DIFFICULTY_KEYWORDS)


def jargon_density(text: str) -> float:
    """Fraction of word tokens that are technical-jargon terms (0..1)."""
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if not words:
        return 0.0
    hits = sum(1 for w in words if w in TECH_JARGON)
    return hits / len(words)
