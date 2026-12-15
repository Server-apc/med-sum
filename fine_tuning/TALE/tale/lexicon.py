"""
TALE term lexicon: term -> lay gloss, mined from the TRAIN-split reference explanations only.

For every term we keep
  gloss     : the most frequent bracket meaning used for that term,
  anchored  : how often references anchored it,
  seen      : how often it occurs in train source reports,
  salience  : anchored / seen  (probability a reference writer explains it when present).
Salience is used to pick the term hints given to the model and to decide which missing
glosses the post-processor should repair.

  python -m tale.lexicon --refs gold/references.jsonl --data data/reports_split.jsonl --out lexicon/tale_lexicon.json
"""

import argparse
import json
import re
from collections import Counter, defaultdict

from tale.clinical import is_negated

# instance-specific anchors ("CT severity score is 12/25") are not reusable lexicon entries
_INSTANCE_RE = re.compile(r"\d+\s*/\s*\d+|\d+\s*(mm|cm|%)", re.I)
# a reusable gloss never names a body side and never repeats its own term
_SIDE_RE = re.compile(r"\b(right|left|bilateral|both sides?)\b", re.I)


def norm(term: str) -> str:
    return re.sub(r"\s+", " ", term.strip().lower())


class Lexicon:
    def __init__(self, entries: dict):
        self.entries = entries
        # longest terms first so "chronic infarct" wins over "infarct"
        self._terms = sorted(entries, key=lambda t: (-len(t.split()), -len(t)))
        self._re = {t: re.compile(rf"(?<![A-Za-z]){re.escape(t)}(?![A-Za-z])", re.I) for t in self._terms}

    @classmethod
    def load(cls, path):
        return cls(json.load(open(path)))

    def gloss(self, term):
        e = self.entries.get(norm(term))
        return e["gloss"] if e else None

    def find(self, text: str):
        """Non-overlapping lexicon terms in `text` -> [(term, start, end)] (longest match wins)."""
        taken, hits = [], []
        for t in self._terms:
            for m in self._re[t].finditer(text):
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue
                taken.append((m.start(), m.end()))
                hits.append((t, m.start(), m.end()))
        return sorted(hits, key=lambda h: h[1])

    def hints(self, source: str, k: int = 8, min_salience: float = 0.15):
        """Rank lexicon terms present in the source report for the model's [TERMS] field."""
        imp = source.split("[IMPRESSION]", 1)[-1]
        scored = {}
        for t, s, _ in self.find(source):
            e = self.entries[t]
            if e["salience"] < min_salience:
                continue
            score = e["salience"]
            score += 0.5 if self._re[t].search(imp) else 0.0          # in the impression
            score -= 0.3 if is_negated(t, source) else 0.0             # only mentioned as absent
            scored[t] = max(scored.get(t, -9), score)
        return sorted(scored, key=lambda t: -scored[t])[:k]


def build(refs, reports, min_count=2):
    gloss_votes = defaultdict(Counter)
    anchored = Counter()
    for r in refs:
        if r["split"] != "train":
            continue
        for t in r.get("terms", []):
            term = norm(t["term"])
            if _INSTANCE_RE.search(term) or len(term) < 3 or len(term.split()) > 6:
                continue
            meaning = t["meaning"].strip()
            anchored[term] += 1
            if _SIDE_RE.search(meaning) or term in meaning.lower():
                continue
            gloss_votes[term][meaning] += 1

    lex = {t: None for t, c in anchored.items() if c >= min_count and gloss_votes[t]}
    probe = Lexicon({t: {"gloss": "", "salience": 1.0} for t in lex})
    have_ref = {r["uid"] for r in refs if r["split"] == "train"}
    seen = Counter()
    for r in reports:
        if r["uid"] in have_ref:
            seen.update({t for t, _, _ in probe.find(r["source"])})
    out = {}
    for t in lex:
        g, gc = gloss_votes[t].most_common(1)[0]
        out[t] = {"gloss": g, "gloss_agreement": round(gc / anchored[t], 3), "anchored": anchored[t],
                  "seen": seen[t], "salience": round(min(1.0, anchored[t] / max(seen[t], 1)), 3)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default="gold/references.jsonl")
    ap.add_argument("--data", default="data/reports_split.jsonl")
    ap.add_argument("--out", default="lexicon/tale_lexicon.json")
    a = ap.parse_args()
    refs = [json.loads(l) for l in open(a.refs)]
    reports = [json.loads(l) for l in open(a.data)]
    lex = build(refs, reports)
    json.dump(dict(sorted(lex.items(), key=lambda kv: -kv[1]["anchored"])), open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"lexicon entries: {len(lex)}")
    for t, e in list(sorted(lex.items(), key=lambda kv: -kv[1]["anchored"]))[:25]:
        print(f"  {t:35s} n={e['anchored']:4d} sal={e['salience']:.2f}  ({e['gloss']})")


if __name__ == "__main__":
    main()
