"""Grouped, stratified train/val/test split + shards for reference generation.

Reports that share the same impression are kept in the same split (template-level
leakage control). Strata = body-region x normal/abnormal.
"""

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path


def region(r):
    t = (r["exam"] + " " + r["body_part"]).upper()
    for k, pats in [("chest", r"THORAX|CHEST|LUNG"), ("head", r"HEAD|BRAIN|CRANI"),
                    ("abdomen", r"ABDOMEN|PELVIS|KUB|LIVER"), ("ent", r"PNS|SINUS|TEMPORAL|NECK|ORBIT|FACE")]:
        if re.search(pats, t):
            return k
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/reports_clean.jsonl")
    ap.add_argument("--test", type=int, default=250)
    ap.add_argument("--val", type=int, default=120)
    ap.add_argument("--shard_size", type=int, default=90)
    a = ap.parse_args()
    random.seed(13)

    R = [json.loads(l) for l in open(a.data)]
    groups = defaultdict(list)
    for r in R:
        key = re.sub(r"\W+", " ", r["impression"].lower()).strip()
        groups[hashlib.sha1(key.encode()).hexdigest()].append(r)

    strata = defaultdict(list)
    for g in groups.values():
        strata[(region(g[0]), g[0]["facts"]["is_normal"])].append(g)
    for s in strata.values():
        random.shuffle(s)

    split = {}
    for name, quota in [("test", a.test), ("val", a.val)]:
        frac = quota / len(R)
        for s in strata.values():
            need, taken = round(frac * sum(len(g) for g in s)), 0
            while s and taken < need:
                g = s.pop()
                if len(g) > 25:            # very common template -> keep in train
                    s.insert(0, g); break
                for r in g:
                    split[r["uid"]] = name
                taken += len(g)
    for r in R:
        split.setdefault(r["uid"], "train")
        r["split"], r["region"] = split[r["uid"]], region(r)

    out = Path("data")
    with open(out / "reports_split.jsonl", "w") as f:
        for r in R:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cnt = defaultdict(int)
    for r in R:
        cnt[r["split"]] += 1
    print(dict(cnt))

    # shards for reference authoring: test first so the evaluation set is completed first
    order = sorted(R, key=lambda r: ({"test": 0, "val": 1, "train": 2}[r["split"]], r["uid"]))
    sd = out / "shards"
    sd.mkdir(exist_ok=True)
    for i in range(0, len(order), a.shard_size):
        with open(sd / f"shard_{i // a.shard_size:02d}.jsonl", "w") as f:
            for r in order[i:i + a.shard_size]:
                f.write(json.dumps({"uid": r["uid"], "split": r["split"], "exam": r["exam"],
                                    "source": r["source"]}, ensure_ascii=False) + "\n")
    print("shards:", len(list(sd.glob("*.jsonl"))))


if __name__ == "__main__":
    main()
