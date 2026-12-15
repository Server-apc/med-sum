"""
TALE post-processing guards: source-grounded, deterministic, auditable.

Each guard compares the generated explanation with the *source report* (never with a reference),
so it can run in deployment. Every edit is logged in an audit trail returned with the text.

  G1 repetition     drop duplicate / near-duplicate sentences (seq2seq looping)
  G2 number         drop sentences whose numbers do not occur in the report
  G3 negation       drop sentences asserting a finding the report explicitly negates
  G4 unsupported    drop sentences asserting a lexicon finding absent from the report
  G5 laterality     swap right/left when the report states the opposite side for that finding
  G6 term anchoring insert the lexicon gloss after the first un-glossed salient term; keep one gloss per term
  G7 closing        enforce the standard closing sentence
  G8 filler         drop model sentences that paraphrase the closing advice
  G0 brackets       cut an unclosed gloss bracket (G6 then re-glosses the term)
  G9 gloss check    replace a model-written meaning that names a side, is circular, or disagrees
                    with the lexicon's agreed meaning (or drop it when the term is not in the lexicon)
  G10 text          fix decoding glitches ("theBrain", "Brain" capitalised mid-sentence)
"""

import re

from tale.clinical import DOCTOR_SENTENCE, numbers, sentences, strip_brackets
from tale.lexicon import Lexicon, norm

FREE_NUMBERS = {"1", "2", "3", "4", "5", "6", "19", "25", "100"}
NEG_IN_SENT = re.compile(r"\b(no|not|without|nor|neither|absence|free of|ruled out|normal)\b", re.I)
SIDE_SWAP = {"right": "left", "left": "right"}


def _jaccard(a, b):
    A, B = set(a.lower().split()), set(b.lower().split())
    return len(A & B) / max(1, len(A | B))


def _src_sentences(source):
    return [s for s in re.split(r"(?<=[.;])\s+|\[(?:FINDINGS|IMPRESSION|EXAM)\]", source) if s and s.strip()]


class TaleGuard:
    def __init__(self, lexicon: Lexicon, gloss_min_salience=0.3, check_min_salience=0.3):
        self.lex = lexicon
        self.gloss_min = gloss_min_salience
        self.check_min = check_min_salience
        self.generic = {"ct scan", "ct", "scan", "x-ray", "normal", "brain", "lungs", "lung", "chest", "head"}

    # ---------------------------------------------------------------- helpers
    def _terms_asserted(self, sent):
        plain = strip_brackets(sent)
        out = []
        for t, s, e in self.lex.find(plain):
            if t in self.generic or self.lex.entries[t]["salience"] < self.check_min:
                continue
            before = plain[max(0, s - 60):s]
            if not NEG_IN_SENT.search(before.split(",")[-1]):
                out.append(t)
        return out

    def _src_negated(self, term, source):
        hits = [s for s in _src_sentences(source) if re.search(rf"(?<![A-Za-z]){re.escape(term)}", s, re.I)]
        return bool(hits) and all(NEG_IN_SENT.search(s[:max(1, s.lower().find(term))]) for s in hits)

    # ---------------------------------------------------------------- main
    def __call__(self, source: str, text: str):
        audit = {k: [] for k in ["bracket_repair", "repetition", "filler", "number", "negation", "unsupported",
                                 "laterality", "gloss_replaced", "gloss_removed", "gloss_inserted",
                                 "gloss_deduplicated", "text_fix", "closing"]}
        src_l = source.lower()
        text = re.sub(r"\b(\w+)(\s+\1\b)+", r"\1", text, flags=re.I)                       # "CT CT scan"
        text = self._text_fix(text, audit)                                                  # G10
        sents = [s for s in sentences(text.replace(DOCTOR_SENTENCE, " ").strip()) if s]
        sents = [s for s in sents if not re.match(r"please discuss these results", s, re.I)]

        kept = []
        for s in sents:
            s = self._balance(s, audit)                                                     # G0
            if not s:
                continue
            if any(_jaccard(s, k) > 0.8 for k in kept):                                   # G1
                audit["repetition"].append(s); continue
            if _jaccard(s, DOCTOR_SENTENCE) > 0.35 and re.search(r"\bdiscuss|explain\b", s, re.I):  # G8
                audit["filler"].append(s); continue
            extra = numbers(strip_brackets(s)) - numbers(source) - FREE_NUMBERS            # G2
            if extra:
                audit["number"].append(s); continue
            asserted = self._terms_asserted(s)
            neg = [t for t in asserted if t in src_l and self._src_negated(t, source)]      # G3
            if neg:
                audit["negation"].append((neg, s)); continue
            unsup = [t for t in asserted if t not in src_l]                                 # G4
            if unsup:
                audit["unsupported"].append((unsup, s)); continue
            kept.append(self._laterality(s, source, audit))                                 # G5

        text = " ".join(kept)
        text = self._verify_glosses(text, audit)                                            # G9
        text = self._anchor(text, source, audit)                                            # G6
        text = re.sub(r"\s+", " ", text).strip()
        if text and not text.endswith((".", "!", "?")):
            text += "."
        audit["closing"].append(True)                                                       # G7
        text = f"{text} {DOCTOR_SENTENCE}".strip()
        return text, {k: v for k, v in audit.items() if v and k != "closing"}

    # body-side words and generic words ignored when comparing two glosses
    _SIDE_RE = re.compile(r"\b(right|left|bilateral|both sides?)\b", re.I)
    _STOP = set("a an the of in on at to and or for with from by is are be that which this as its it "
                "your you part parts area areas small".split())

    def _content(self, s):
        return {w for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in self._STOP}

    def _verify_glosses(self, text, audit):
        """G9: check every bracket meaning the model wrote. A meaning that names a body side, repeats the
        term itself, or disagrees with the lexicon's agreed meaning is replaced by the lexicon meaning;
        if the term is not in the lexicon, such a meaning is removed (G6 may then add one)."""
        terms = sorted(self.lex.entries, key=len, reverse=True)

        def fix(m):
            before, gloss = m.group(1), m.group(2)
            low = before.lower()
            term = next((t for t in terms if low.endswith(t) and
                         (len(low) == len(t) or not low[-len(t) - 1].isalnum())), None)
            word = term or (re.findall(r"[A-Za-z][\w\-]*", before) or [""])[-1].lower()
            circular = bool(word) and word in gloss.lower()
            sided = bool(self._SIDE_RE.search(gloss))
            ent = self.lex.entries.get(term) if term else None
            reliable = ent is not None and ent["anchored"] >= 3 and ent["gloss_agreement"] >= 0.3
            disagrees = False
            if reliable:
                a, b = self._content(gloss), self._content(ent["gloss"])
                disagrees = bool(a) and len(a & b) / len(a | b) < 0.15
            if not (circular or sided or disagrees):
                return m.group(0)
            if ent is not None and not self._SIDE_RE.search(ent["gloss"]):
                audit["gloss_replaced"].append((term, gloss, ent["gloss"]))
                return f"{before} ({ent['gloss']})"
            audit["gloss_removed"].append((word, gloss))
            return before
        return re.sub(r"([^()]*?)\s+\(([^()]{3,200})\)", fix, text)

    @staticmethod
    def _text_fix(text, audit):
        """G10: decoding glitches such as "theBrain" and anatomy words capitalised mid-sentence."""
        fixed = re.sub(r"\b([a-z]{2,})(Brain|Lungs?|Skull|Chest|Head|Kidneys?|Liver|Spine)\b",
                       lambda m: f"{m.group(1)} {m.group(2).lower()}", text)
        fixed = re.sub(r"(?<=[a-z,] )(Brain|Lungs?|Skull|Chest|Kidneys?|Liver|Spine)\b", lambda m: m.group(1).lower(), fixed)
        if fixed != text:
            audit["text_fix"].append(True)
        return fixed

    @staticmethod
    def _balance(sent, audit):
        """G0: a gloss bracket left open (or a stray ')') is a broken gloss -> cut it; G6 re-glosses the term."""
        opens, closes = sent.count("("), sent.count(")")
        if opens == closes:
            return sent
        fixed = sent
        if opens > closes:
            i = fixed.rfind("(")
            fixed = fixed[:i].rstrip(" ,;")
            fixed = fixed + "." if fixed and not fixed.endswith((".", "!", "?")) else fixed
        else:
            fixed = fixed.replace(")", "", closes - opens)
        audit["bracket_repair"].append(sent)
        return fixed if len(fixed.split()) >= 4 else ""

    def _laterality(self, sent, source, audit):
        m_side = re.findall(r"\b(right|left)\b", sent, re.I)
        if len(set(x.lower() for x in m_side)) != 1:
            return sent
        side = m_side[0].lower()
        for t, _, _ in self.lex.find(strip_brackets(sent)):
            if t in self.generic:
                continue
            ss = [s.lower() for s in _src_sentences(source) if t in s.lower()]
            if not ss:
                continue
            has_same = any(re.search(rf"\b{side}\b", s) for s in ss)
            has_opp = any(re.search(rf"\b{SIDE_SWAP[side]}\b", s) for s in ss)
            has_both = any(re.search(r"\b(bilateral|both)\b", s) for s in ss)
            if has_opp and not has_same and not has_both:
                fixed = re.sub(rf"\b{side}\b", SIDE_SWAP[side], sent, flags=re.I)
                audit["laterality"].append((t, sent))
                return fixed
        return sent

    def _anchor(self, text, source, audit):
        glossed = set()
        # dedupe: keep the first bracket gloss per term
        def dedupe(m):
            key = norm(m.group(1))
            if key in glossed:
                audit["gloss_deduplicated"].append(m.group(1))
                return m.group(1)
            glossed.add(key)
            return m.group(0)
        text = re.sub(r"([A-Za-z][\w'/\-]*(?:\s+[A-Za-z][\w'/\-]*){0,4})\s+\(([^()]{3,200})\)", dedupe, text)

        bracket_text = " ".join(re.findall(r"\(([^()]*)\)", text)).lower()
        already = {t for t, _, _ in self.lex.find(text) if re.search(
            rf"{re.escape(t)}\s*\(", text, re.I)}
        offset = 0
        for t, s, e in self.lex.find(text):
            if t in already or t in self.generic:
                continue
            ent = self.lex.entries[t]
            if ent["salience"] < self.gloss_min or t not in source.lower():
                continue
            s2, e2 = s + offset, e + offset
            # skip if inside a bracket or already followed by a bracket
            if text[:s2].count("(") > text[:s2].count(")") or text[e2:e2 + 2].strip().startswith("("):
                continue
            if t in bracket_text:
                continue
            ins = f" ({ent['gloss']})"
            text = text[:e2] + ins + text[e2:]
            offset += len(ins)
            already.add(t)
            audit["gloss_inserted"].append(t)
        return text
