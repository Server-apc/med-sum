"""Shared clinical-text utilities for TALE (validation, post-processing, evaluation)."""

import re

DOCTOR_SENTENCE = "Please discuss these results with your doctor, who can explain what they mean for you."

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
# "<term> (<meaning>)"  -- term = up to 6 tokens immediately before the bracket
ANCHOR_RE = re.compile(r"([A-Za-z0-9][A-Za-z0-9'/+\-]*(?:\s+[A-Za-z0-9'/+\-]+){0,5})\s+\(([^()]{3,200})\)")
NUM_RE = re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?")
NEG_CUES = r"(?:no|not|without|absence of|negative for|free of|ruled out|nor|neither)"
UNCERTAIN_RE = re.compile(r"\b(suggest\w*|likely|possib\w*|suspicious|suspect\w*|probabl\w*|may|might|could|"
                          r"consistent with|cannot be ruled out|differential|indeterminate|query)\b", re.I)
LATERALITY_RE = re.compile(r"\b(right|left|bilateral|both)\b", re.I)


def sentences(text: str):
    return [s.strip() for s in SENT_SPLIT_RE.split(text.strip()) if s.strip()]


def numbers(text: str):
    return set(NUM_RE.findall(text))


def strip_brackets(text: str) -> str:
    """Remove the bracketed lay glosses -> the 'plain' layer of an explanation."""
    return re.sub(r"\s*\([^()]*\)", "", text)


def bracket_spans(text: str):
    return re.findall(r"\(([^()]*)\)", text)


def is_negated(term: str, text: str, window: int = 6) -> bool:
    """True if every mention of `term` in `text` is in a negated context (NegEx-lite)."""
    hits = [m.start() for m in re.finditer(re.escape(term), text, re.I)]
    if not hits:
        return False
    for h in hits:
        sent_start = max(text.rfind(".", 0, h), text.rfind(";", 0, h)) + 1
        prefix = text[sent_start:h].split()[-window:]
        if not re.search(rf"\b{NEG_CUES}\b", " ".join(prefix), re.I):
            return False
    return True
