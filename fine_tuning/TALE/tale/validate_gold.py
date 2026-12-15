"""
Automatic acceptance check for Claude-authored reference explanations (see gold/STYLE_GUIDE.md).

  python -m tale.validate_gold --inputs data/shards/shard_03.jsonl --outputs gold/claude/shard_03
Exit code 0 only when every input uid has exactly one valid record.
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path

from tale.clinical import DOCTOR_SENTENCE, numbers, sentences, strip_brackets

NAME_RE = re.compile(r"\b(Dr\.?\s|Bansal|Jaslok|Mr\.|Mrs\.|\[PATIENT\]|\[DATE\])")
URGENCY = {"routine", "follow_up", "prompt"}
# numbers allowed in explanations without appearing in the report
FREE_NUMBERS = {"1", "2", "3", "4", "5", "6", "19", "25", "100"}


def load_outputs(path):
    files = sorted(glob.glob(str(Path(path) / "*.jsonl"))) if Path(path).is_dir() else [path]
    recs, errs = {}, []
    for f in files:
        for i, line in enumerate(open(f), 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                errs.append(f"{Path(f).name}:{i} invalid JSON ({e})")
                continue
            recs.setdefault(r.get("uid"), []).append(r)
    return recs, errs


def check(rec, src):
    e = []
    exp = rec.get("explanation", "")
    words = len(exp.split())
    n_sent = len(sentences(exp))
    if not 70 <= words <= 240:
        e.append(f"length {words} words (want 90-190)")
    if not 5 <= n_sent <= 13:
        e.append(f"{n_sent} sentences (want 8-10)")
    if not exp.rstrip().endswith(DOCTOR_SENTENCE):
        e.append("missing closing doctor sentence")
    if NAME_RE.search(exp):
        e.append("contains a name/placeholder")
    if rec.get("urgency") not in URGENCY:
        e.append(f"bad urgency {rec.get('urgency')!r}")
    terms = rec.get("terms") or []
    if not 1 <= len(terms) <= 10:
        e.append(f"{len(terms)} anchored terms (want 2-8)")
    for t in terms:
        term, meaning = t.get("term", ""), t.get("meaning", "")
        if f"{term} ({meaning})" not in exp:
            e.append(f"term not anchored verbatim: '{term} ({meaning[:30]}...)'")
    extra = numbers(strip_brackets(exp)) - numbers(src) - FREE_NUMBERS
    if extra:
        e.append(f"numbers not in report: {sorted(extra)}")
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--outputs", required=True)
    a = ap.parse_args()

    src = {json.loads(l)["uid"]: json.loads(l) for l in open(a.inputs)}
    recs, errs = load_outputs(a.outputs)
    for uid in src:
        if uid not in recs:
            errs.append(f"{uid}: MISSING")
        elif len(recs[uid]) > 1:
            errs.append(f"{uid}: duplicated {len(recs[uid])}x")
        else:
            for msg in check(recs[uid][0], src[uid]["source"]):
                errs.append(f"{uid}: {msg}")
    for uid in recs:
        if uid not in src:
            errs.append(f"{uid}: unknown uid (not in this shard)")

    done = sum(1 for u in src if u in recs)
    print(f"{done}/{len(src)} uids present, {len(errs)} problems")
    for m in errs[:80]:
        print("  -", m)
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
