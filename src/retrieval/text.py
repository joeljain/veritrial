"""Text normalization and tokenization for trial search."""

from __future__ import annotations

import re

TOKEN = re.compile(r"[a-z0-9]+")
TRIPLE_NEGATIVE = re.compile(r"\btriple[- ]negative\b")
POLARITY = re.compile(
    r"\b(her-?2|er|pr|pgr|hr)\s*[-/ ]?\s*(positive|negative|pos|neg|\+|-)(?![a-z])"
)
SIGNS = {
    "positive": "pos",
    "pos": "pos",
    "+": "pos",
    "negative": "neg",
    "neg": "neg",
    "-": "neg",
}


def _polarity_token(match: re.Match) -> str:
    marker = match.group(1).replace("-", "")
    return f" {marker}{SIGNS[match.group(2)]} "


def normalize(text: str) -> str:
    """Lowercase, and turn marker polarity into one token (HER2+ -> her2pos)."""
    text = TRIPLE_NEGATIVE.sub("tnbc", text.lower())
    return POLARITY.sub(_polarity_token, text)


def tokenize(text: str) -> list[str]:
    """Split normalized text into alphanumeric tokens."""
    return TOKEN.findall(normalize(text))
