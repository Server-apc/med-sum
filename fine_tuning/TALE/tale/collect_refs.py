"""Merge validated per-shard references into gold/references.jsonl (+ split labels)."""

import glob
import json
from pathlib import Path

from tale.validate_gold import check

ROOT = Path(__file__).resolve().parents[1]


def main():
    reports = {json.loads(l)["uid"]: json.loads(l) for l in open(ROOT / "data/reports_split.jsonl")}
    refs, bad = {}, 0
    for f in sorted(glob.glob(str(ROOT / "gold/claude/*/*.jsonl"))):
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["uid"] not in reports or check(r, reports[r["uid"]]["source"]):
                bad += 1
                continue
            r["split"] = reports[r["uid"]]["split"]
            refs[r["uid"]] = r
    with open(ROOT / "gold/references.jsonl", "w") as f:
        for r in refs.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = {}
    for r in refs.values():
        by[r["split"]] = by.get(r["split"], 0) + 1
    print(f"references: {len(refs)}/{len(reports)} {by}  rejected={bad}")


if __name__ == "__main__":
    main()
