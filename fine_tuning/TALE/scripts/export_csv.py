"""
Export the TALE dataset as CSV, one row per original report row (same sample_id / source_file as
gemma_output/target_summary_v2.csv), with the cleaned report and the reference explanation.

  python scripts/export_csv.py        # -> data/tale_dataset.csv
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    old = pd.read_csv(ROOT.parent / "gemma_output/target_summary_v2.csv")
    reports = [json.loads(l) for l in open(ROOT / "data/reports_split.jsonl")]
    refs = {json.loads(l)["uid"]: json.loads(l) for l in open(ROOT / "gold/references.jsonl")}
    by_sample = {sid: r for r in reports for sid in r["sample_ids"]}

    rows = []
    for _, o in old.iterrows():
        r = by_sample.get(int(o["sample_id"]))
        ref = refs.get(r["uid"]) if r else None
        rows.append({
            "sample_id": o["sample_id"], "source_file": o["source_file"],
            "uid": r["uid"] if r else "", "split": r["split"] if r else "rejected",
            "modality": o["modality"], "body_part": o["body_part"],
            "exam": r["exam"] if r else "", "findings_clean": r["findings"] if r else "",
            "impression_clean": r["impression"] if r else "",
            "ct_severity": (r["facts"]["ct_severity"] if r else None), "corads": (r["facts"]["corads"] if r else None),
            "explanation": ref["explanation"] if ref else "",
            "terms": " | ".join(f"{t['term']}: {t['meaning']}" for t in ref["terms"]) if ref else "",
            "urgency": ref["urgency"] if ref else "",
            "old_medgemma_summary": o["generated_summary"],
        })
    df = pd.DataFrame(rows)
    out = ROOT / "data/tale_dataset.csv"
    df.to_csv(out, index=False)
    have = (df["explanation"] != "").sum()
    print(f"{out}: {len(df)} rows, {have} with an explanation, {df['uid'].nunique()} unique reports")
    print(df["split"].value_counts().to_dict())


if __name__ == "__main__":
    main()
